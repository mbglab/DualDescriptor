# Copyright (C) 2005-2026, Bin-Guang Ma (mbg@mail.hzau.edu.cn); SPDX-License-Identifier: MIT
# The Coupled Dual Descriptor (TS-TS form) implemented with PyTorch
# This program is for the demonstration of methodology and not fully refined.
# Author: Bin-Guang Ma (assisted by DeepSeek); Date: 2025-7-29 ~ 2026-11-30
#
# Two interchangeable regression schemes are provided:
#   (a) grad_train + predict_t / t_generate : the m-dimensional model output is fitted directly
#   (b) reg_train  + predict_r / r_generate : a trainable linear regression head maps m -> target_dim
#
# Sequence generation methods (all assume rank_mode != 'pad' and a trained model):
#   * generate(L, tau)         : after self_train  – target = global mean_t
#   * t_generate(L, tau, t)    : after grad_train  – target vector t (default: mean_t)
#   * r_generate(L, r, tau)    : after reg_train   – target vector r (required)
#   * c_generate(L, c, tau)    : after cls_train   – target class c (required)
#   * l_generate(L, l, tau)    : after lbl_train   – target multi-label vector l (required)
#
# The model couples two Dual Descriptor layers:
#   - Character layer (first): processes character sequences into a sequence of
#     m1-dimensional vectors N1(k) (k = 0..T1-1).
#   - Numerical layer (second): takes the vector sequence produced by the character
#     layer (optionally projected to vec_dim2 dimensions) and processes it with
#     window extraction and the numerical Dual Descriptor, yielding m2-dimensional
#     vectors N2(k) (k = 0..T2-1).
# The final sequence representation is the mean of N2(k) over all windows.
# All parameters of the two layers can be configured independently. When the
# character-layer output dimension m1 differs from the numerical-layer input
# dimension vec_dim2, a trainable linear projection is inserted between them.
#
# Execution model:
#   Both N(k) kernels evaluate the basis function on the fly with a byte-budgeted
#   chunk and recompute it in the backward pass, so the [chunk, m, m, o] basis tensor is
#   never retained between the forward and the backward pass. Within a training batch the
#   character layer runs once over all tokens of the batch and the numerical layer once
#   over all windows, which keeps the kernel count proportional to the batch rather than
#   to the number of sequences. All inference paths run under torch.no_grad().

import math
import random
import itertools
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy


def _basis(k_idx, omega, periods):
    """
    Basis tensor phi(k)[i,j,g] = cos(2*pi*k / period[i,j,g]) for a batch of positions.

    Args:
        k_idx (Tensor): Position indices, shape [n] (integer dtype).
        omega (Tensor): Pre-scaled angular frequencies 2*pi/period, shape [m, m, o].
        periods (Tensor): Periods of the basis functions, shape [m, m, o].

    Returns:
        Tensor of shape [n, m, m, o].

    The phase is reduced modulo the period before the multiply. Because the basis is
    periodic in k with period[i,j,g], this leaves the value unchanged while keeping the
    argument of cos inside [0, 2*pi), so the float32 phase error does not grow with the
    position index.
    """
    k = k_idx.to(torch.float32).view(-1, 1, 1, 1)
    return torch.cos(torch.remainder(k, periods) * omega)


def _nk_rows(x, P, omega, periods, k_idx, chunk):
    """
    N(k)_i = sum_j x_j sum_g P[i,j,g] cos(2*pi*k/period[i,j,g]) for n rows, in chunks.

    Args:
        x (Tensor): Token/window vectors, shape [n, m].
        P (Tensor): Basis coefficients, shape [m, m, o].
        omega (Tensor): Angular frequencies, shape [m, m, o].
        periods (Tensor): Periods, shape [m, m, o].
        k_idx (Tensor): Position indices, shape [n].
        chunk (int): Maximum number of rows per basis chunk.

    Returns:
        Tensor of shape [n, m].
    """
    n = x.shape[0]
    if n == 0:
        return x.new_empty(0, P.shape[0])
    outs = []
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        phi = _basis(k_idx[start:stop], omega, periods)
        outs.append(torch.einsum('bj,ijg,bijg->bi', x[start:stop], P, phi))
    return outs[0] if len(outs) == 1 else torch.cat(outs, 0)


class _NkKernel(torch.autograd.Function):
    """
    Autograd wrapper around _nk_rows that does not retain the basis tensor.

    The basis depends only on the position indices and on the fixed `omega` buffer, so the
    backward pass recomputes it chunk by chunk instead of keeping the whole
    [n, m, m, o] tensor alive from the forward pass. Activation memory for this operator
    therefore drops from O(n*m*m*o) to O(chunk*m*m*o), and the chunk is chosen from a byte
    budget rather than from a token count.
    """

    @staticmethod
    def forward(ctx, x, P, omega, periods, k_idx, chunk):
        ctx.save_for_backward(x, P, omega, periods, k_idx)
        ctx.chunk = chunk
        with torch.no_grad():
            return _nk_rows(x, P, omega, periods, k_idx, chunk)

    @staticmethod
    def backward(ctx, grad_out):
        x, P, omega, periods, k_idx = ctx.saved_tensors
        n = x.shape[0]
        gx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        gP = torch.zeros_like(P) if ctx.needs_input_grad[1] else None
        for start in range(0, n, ctx.chunk):
            stop = min(n, start + ctx.chunk)
            phi = _basis(k_idx[start:stop], omega, periods)
            xs = x[start:stop]
            gs = grad_out[start:stop]
            if gx is not None:
                gx[start:stop] = torch.einsum('bi,ijg,bijg->bj', gs, P, phi)
            if gP is not None:
                gP += torch.einsum('bi,bj,bijg->ijg', gs, xs, phi)
        return gx, gP, None, None, None, None


class CoupledDualDescriptorTsTs(nn.Module):
    """
    Coupled Dual Descriptor with two layers (character layer first, numerical layer second).

    Character layer:
      - tensor P_char ∈ R^{m1×m1×o1} of basis coefficients
      - embedding: k-mer token embeddings in R^{m1}
      - indexed periods: period[i,j,g] = i*(m1*o1) + j*o1 + g + 2
      - basis function phi_{i,j,g}(k) = cos(2π * k / period[i,j,g])
      - supports 'linear' or 'nonlinear' (step-by-rank) k-mer extraction

    Numerical layer:
      - input is a sequence of real vec_dim2-dimensional vectors
      - trainable square linear map M_num ∈ R^{m2×m2} (m2 = vec_dim2)
      - tensor P_num ∈ R^{m2×m2×o2} of basis coefficients
      - indexed periods: period[i,j,g] = i*(m2*o2) + j*o2 + g + 2
      - basis function phi_{i,j,g}(k) = cos(2π * k / period[i,j,g])
      - supports 'linear' or 'nonlinear' window extraction
      - rank_op reduces each rank2-length window of vectors into a single vector:
        'avg', 'sum', 'max', or a user-supplied callable

    A trainable linear projection maps the character-layer output (dimension m1)
    to the numerical-layer input dimension (vec_dim2) when they differ.

    The coupled model supports:
      - regression without a head (grad_train + predict_t / t_generate)
      - regression with a linear head (reg_train + predict_r / r_generate)
      - multi-class classification (cls_train / predict_c / c_generate)
      - multi-label classification (lbl_train + predict_l / l_generate)
      - self-training (self_train / generate)
      - auxiliary description of the intermediate representations (describe,
        describe_char, S) and of the pattern deviation (D, d)
      - all corresponding prediction and generation methods.

    Memory model:
      The intermediate basis tensor of an N(k) kernel has shape [tokens, m, m, o]. It is
      produced one chunk at a time and recomputed in the backward pass, so the chunk size
      (derived from NK_CHUNK_BYTES, a byte budget) bounds it independently of the training
      batch size.
    """

    # Byte budget for one basis chunk of an N(k) kernel. The chunk length in tokens is
    # NK_CHUNK_BYTES // (4 * m * m * o), so the budget - and not a token count - decides how
    # much memory the kernel may use, for any combination of m and o.
    NK_CHUNK_BYTES = 128 * 2 ** 20

    # The statistics pass is a one-off sweep, so it uses a tighter budget and keeps its
    # peak footprint low even for large model dimensions.
    STATS_CHUNK_BYTES = 32 * 2 ** 20

    # The statistics pass works through the sequences a group at a time. A group holds at
    # most STATS_GROUP_SEQUENCES sequences and at most as many tokens as STATS_GROUP_BYTES
    # allows for the character-layer activations, so a long sequence cannot make one group
    # arbitrarily large.
    STATS_GROUP_SEQUENCES = 64
    STATS_GROUP_BYTES = 64 * 2 ** 20

    def __init__(self, charset,
                 char_rank=1, char_rank_mode='drop', char_vec_dim=2, char_num_basis=5,
                 char_mode='linear', char_user_step=None,
                 num_rank=1, num_rank_op='avg', num_rank_mode='drop',
                 num_vec_dim=2, num_num_basis=5, num_mode='linear', num_user_step=None,
                 device='cuda',
                 mean_weight='sequence'):
        """
        Initialize the Coupled Dual Descriptor model.

        Args:
            charset (list): List of characters in the alphabet (e.g., ['A','C','G','T'])
            char_rank (int): Length of character k-mers
            char_rank_mode (str): 'pad' or 'drop' – how to handle incomplete fragments
            char_vec_dim (int): Character-layer embedding dimension (m1)
            char_num_basis (int): Number of basis functions per pair in character layer (o1)
            char_mode (str): 'linear' or 'nonlinear' – character token extraction mode
            char_user_step (int, optional): Step size for nonlinear character extraction
            num_rank (int): Length of numerical windows
            num_rank_op (str): 'avg', 'sum', 'max', or 'user_func' – window reduction
            num_rank_mode (str): 'pad' or 'drop' – how to handle incomplete numerical windows
            num_vec_dim (int): Numerical-layer input/output dimension (vec_dim2 = m2)
            num_num_basis (int): Number of basis functions per pair in numerical layer (o2)
            num_mode (str): 'linear' or 'nonlinear' – numerical window extraction mode
            num_user_step (int, optional): Step size for nonlinear numerical extraction
            device (str): 'cuda' or 'cpu'
            mean_weight (str): 'sequence' or 'window' – how the per-sequence
                representations are combined into mean_t
        """
        super().__init__()
        # Character layer hyperparameters
        self.charset = list(charset)
        self.char_rank = char_rank
        self.char_rank_mode = char_rank_mode
        self.m1 = char_vec_dim
        self.o1 = char_num_basis
        if char_mode not in ('linear', 'nonlinear'):
            raise ValueError(f"char_mode must be 'linear' or 'nonlinear', got {char_mode!r}")
        self.char_mode = char_mode
        self.char_step = char_user_step

        # Numerical layer hyperparameters
        self.vec_dim2 = num_vec_dim
        self.rank2 = num_rank
        self.rank_op2 = num_rank_op
        self.rank_mode2 = num_rank_mode
        self.m2 = num_vec_dim  # output dimension of numerical layer equals its input dimension
        self.o2 = num_num_basis
        if num_mode not in ('linear', 'nonlinear'):
            raise ValueError(f"num_mode must be 'linear' or 'nonlinear', got {num_mode!r}")
        self.num_mode = num_mode
        self.num_step = num_user_step

        # Optional user function for numerical layer 'user_func' rank operation
        self.user_func_num = None

        # Device
        if mean_weight not in ('sequence', 'window'):
            raise ValueError("mean_weight must be 'sequence' or 'window', got "
                             f"{mean_weight!r}")
        self.mean_weight = mean_weight
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # ---------- Character layer tokens and parameters ----------
        toks = []
        if self.char_rank_mode == 'pad':
            for r in range(1, self.char_rank + 1):
                for prefix in itertools.product(self.charset, repeat=r):
                    tok = ''.join(prefix).ljust(self.char_rank, '_')
                    toks.append(tok)
        else:
            toks = [''.join(p) for p in itertools.product(self.charset, repeat=self.char_rank)]
        self.tokens = sorted(set(toks))
        self.token_to_idx = {token: idx for idx, token in enumerate(self.tokens)}
        self.idx_to_token = {idx: token for idx, token in enumerate(self.tokens)}

        self.embedding = nn.Embedding(len(self.tokens), self.m1)
        self.P_char = nn.Parameter(torch.empty(self.m1, self.m1, self.o1))

        periods_char = torch.zeros(self.m1, self.m1, self.o1, dtype=torch.float32)
        for i in range(self.m1):
            for j in range(self.m1):
                for g in range(self.o1):
                    periods_char[i, j, g] = i * (self.m1 * self.o1) + j * self.o1 + g + 2
        self.register_buffer('periods_char', periods_char, persistent=False)
        self.register_buffer('omega_char', ((2 * math.pi) / periods_char.double()).float(),
                             persistent=False)

        # ---------- Numerical layer parameters ----------
        self.M_num = nn.Linear(self.vec_dim2, self.m2, bias=False)
        self.P_num = nn.Parameter(torch.empty(self.m2, self.m2, self.o2))

        periods_num = torch.zeros(self.m2, self.m2, self.o2, dtype=torch.float32)
        for i in range(self.m2):
            for j in range(self.m2):
                for g in range(self.o2):
                    periods_num[i, j, g] = i * (self.m2 * self.o2) + j * self.o2 + g + 2
        self.register_buffer('periods_num', periods_num, persistent=False)
        self.register_buffer('omega_num', ((2 * math.pi) / periods_num.double()).float(),
                             persistent=False)

        # ---------- Projection between layers (if dimensions differ) ----------
        if self.m1 != self.vec_dim2:
            self.proj = nn.Linear(self.m1, self.vec_dim2, bias=True)
        else:
            self.proj = None

        # ---------- Statistics and trained flag ----------
        self.register_buffer('_trained', torch.zeros(1, dtype=torch.bool))
        self.register_buffer('_mean_t', torch.zeros(self.m2))
        self.register_buffer('_mean_token_count', torch.zeros(1, dtype=torch.float64))
        self.register_buffer('_mean_vector_count', torch.zeros(1, dtype=torch.float64))

        # ---------- Lazily created prediction heads ----------
        self.num_classes = None
        self.classifier = None
        self.num_labels = None
        self.labeller = None
        self.target_dim = None
        self.regresser = None

        self.reset_parameters()
        self.to(self.device)

    # ---------- buffer accessors ----------
    @property
    def trained(self):
        """True once a training method has fitted this model (persisted)."""
        return bool(self._trained.item())

    @trained.setter
    def trained(self, value):
        self._trained.fill_(bool(value))

    @property
    def mean_t(self):
        """Mean of N2(k) over all training windows, as a numpy array (persisted)."""
        return self._mean_t.detach().cpu().numpy()

    @mean_t.setter
    def mean_t(self, value):
        flat = torch.as_tensor(value, dtype=torch.float32).detach().flatten()
        if flat.numel() != self.m2:
            raise ValueError(f"mean_t must have {self.m2} elements, got {flat.numel()}")
        self._mean_t.copy_(flat.to(self._mean_t.device))

    @property
    def mean_token_count(self):
        """Average number of character tokens per training sequence (persisted)."""
        return float(self._mean_token_count.item())

    @mean_token_count.setter
    def mean_token_count(self, value):
        self._mean_token_count.fill_(float(value))

    @property
    def mean_vector_count(self):
        """Average number of extracted numerical windows per training sequence (persisted)."""
        return float(self._mean_vector_count.item())

    @mean_vector_count.setter
    def mean_vector_count(self, value):
        self._mean_vector_count.fill_(float(value))

    def set_user_func_num(self, func):
        """Set a custom user function for the 'user_func' rank operation in numerical layer."""
        if callable(func):
            self.user_func_num = func
        else:
            raise ValueError("User function must be callable")

    def reset_parameters(self):
        """Initialize model parameters with appropriate distributions."""
        nn.init.uniform_(self.embedding.weight, -0.5, 0.5)
        nn.init.uniform_(self.P_char, -0.1, 0.1)
        nn.init.uniform_(self.M_num.weight, -0.5, 0.5)
        nn.init.uniform_(self.P_num, -0.1, 0.1)
        if self.proj is not None:
            nn.init.xavier_uniform_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
        if self.classifier is not None:
            nn.init.normal_(self.classifier.weight, 0, 0.01)
            if self.classifier.bias is not None:
                nn.init.constant_(self.classifier.bias, 0)
        if self.labeller is not None:
            nn.init.xavier_uniform_(self.labeller.weight)
            nn.init.zeros_(self.labeller.bias)
        if self.regresser is not None:
            nn.init.xavier_uniform_(self.regresser.weight)
            nn.init.zeros_(self.regresser.bias)

    # ---------- chunking ----------
    def _chunk(self, m, o, budget_bytes=None):
        """Rows per basis chunk for a layer with model dimension m and basis count o."""
        if budget_bytes is None:
            budget_bytes = self.NK_CHUNK_BYTES
        per_row = max(1, 4 * m * m * o)
        return max(1, int(budget_bytes // per_row))

    # ---------- Character layer tokenization & N(k) ----------
    def char_token_to_indices(self, token_list):
        """Convert list of character tokens to tensor of indices."""
        return torch.tensor([self.token_to_idx[tok] for tok in token_list], device=self.device)

    def char_extract_tokens(self, seq):
        """
        Extract k-mer tokens from a character sequence based on character-layer settings.

        - 'linear': Slide window by 1 step, extracting contiguous kmers of length = char_rank
        - 'nonlinear': Slide window by custom step (or char_rank if step not specified)

        For nonlinear mode, handles incomplete trailing fragments using:
        - 'pad': Pads with '_' to maintain kmer length
        - 'drop': Discards incomplete fragments
        """
        L = len(seq)
        if self.char_mode == 'linear':
            return [seq[i:i + self.char_rank] for i in range(L - self.char_rank + 1)]
        toks = []
        step = self.char_step or self.char_rank
        for i in range(0, L, step):
            frag = seq[i:i + self.char_rank]
            if self.char_rank_mode == 'pad':
                toks.append(frag if len(frag) == self.char_rank else frag.ljust(self.char_rank, '_'))
            elif self.char_rank_mode == 'drop' and len(frag) == self.char_rank:
                toks.append(frag)
        return toks

    def _char_batch_compute_Nk(self, k_tensor, token_indices, budget_bytes=None):
        """
        Vectorized computation of N1(k) vectors for a batch of positions and tokens.

        The basis tensor is produced chunk by chunk from the byte budget and recomputed in
        the backward pass, so memory does not grow with the number of positions.

        Args:
            k_tensor: Tensor of position indices [batch_size] (integer or float dtype).
            token_indices: Tensor of token indices [batch_size].

        Returns:
            Tensor of N1(k) vectors [batch_size, m1].
        """
        x = self.embedding(token_indices)
        return _NkKernel.apply(x, self.P_char, self.omega_char, self.periods_char,
                               k_tensor.long(),
                               self._chunk(self.m1, self.o1, budget_bytes))

    # ---------- Numerical layer window extraction & N(k) ----------
    def _apply_op_num(self, windows):
        """
        Apply rank_op to a batch of numerical vector windows.

        Args:
            windows (Tensor): shape [..., rank2, vec_dim2]

        Returns:
            Tensor of shape [..., vec_dim2]
        """
        if self.rank_op2 == 'sum':
            return windows.sum(dim=-2)
        elif self.rank_op2 == 'avg':
            return windows.mean(dim=-2)
        elif self.rank_op2 == 'max':
            return windows.max(dim=-2).values
        elif self.rank_op2 == 'user_func':
            if self.user_func_num is not None and callable(self.user_func_num):
                shape = windows.shape[:-2]
                flat = windows.reshape(-1, windows.shape[-2], self.vec_dim2)
                outs = [self.user_func_num(flat[i]) for i in range(flat.shape[0])]
                return torch.stack(outs).reshape(*shape, self.vec_dim2)
            else:
                return torch.sigmoid(windows.mean(dim=-2))
        else:
            raise ValueError(f"Unknown rank_op: {self.rank_op2}")

    def num_extract_vectors(self, seq_vectors):
        """
        Extract window vectors from a vector sequence according to numerical-layer
        processing mode and rank operation.

        - 'linear': slide a window of length rank2 by step 1.
        - 'nonlinear': slide by custom step (or rank2 if step is not specified).

        For nonlinear mode, incomplete trailing fragments are handled as:
        - 'pad': pad with zero vectors to maintain window length
        - 'drop': discard incomplete fragments

        All windows of a sequence are produced by a single strided view
        (Tensor.unfold), so the cost is one reduction over the window axis whatever the
        sequence length.

        Args:
            seq_vectors (list or tensor): Input vector sequence, shape [L, vec_dim2]

        Returns:
            Tensor of shape [num_windows, vec_dim2] on self.device.
        """
        if not isinstance(seq_vectors, torch.Tensor):
            seq_vectors = torch.tensor(seq_vectors, dtype=torch.float32, device=self.device)
        else:
            seq_vectors = seq_vectors.to(self.device)
            if seq_vectors.dtype != torch.float32:
                seq_vectors = seq_vectors.float()

        L = seq_vectors.shape[0]
        r = self.rank2
        if L < r:
            return torch.empty(0, self.vec_dim2, device=self.device, dtype=seq_vectors.dtype)

        step = 1 if self.num_mode == 'linear' else (self.num_step if self.num_step is not None
                                                    else r)
        if step <= 0:
            raise ValueError("num step must be positive")

        windows = seq_vectors.unfold(0, r, step).transpose(1, 2)   # [T2, rank2, vec_dim2]
        if self.num_mode == 'nonlinear' and self.rank_mode2 == 'pad':
            # The trailing fragment is padded with zero vectors to a full window.
            nxt = windows.shape[0] * step
            if nxt < L:
                tail = seq_vectors[nxt:]
                padding = torch.zeros(r - tail.shape[0], self.vec_dim2,
                                      device=self.device, dtype=seq_vectors.dtype)
                windows = torch.cat([windows, torch.cat([tail, padding]).unsqueeze(0)], dim=0)
        return self._apply_op_num(windows)

    def _num_batch_compute_Nk(self, k_tensor, vectors, budget_bytes=None):
        """
        Vectorized computation of N2(k) vectors for a batch of window positions and
        window representations.

        Args:
            k_tensor: Tensor of window indices [batch_size] (integer or float dtype).
            vectors: Window representations [batch_size, vec_dim2].

        Returns:
            Tensor of N2(k) vectors [batch_size, m2].
        """
        x = self.M_num(vectors)
        return _NkKernel.apply(x, self.P_num, self.omega_num, self.periods_num,
                               k_tensor.long(),
                               self._chunk(self.m2, self.o2, budget_bytes))

    def _resolve_step_num(self):
        """Return the window step used by num_extract_vectors, with sanity checks."""
        if self.num_mode == 'linear':
            return 1
        step = self.num_step if self.num_step is not None else self.rank2
        if step <= 0:
            raise ValueError("num step must be positive")
        return step

    def _resolve_step_char(self):
        """Return the character token step used by char_extract_tokens."""
        if self.char_mode == 'linear':
            return 1
        step = self.char_step or self.char_rank
        if step <= 0:
            raise ValueError("char step must be positive")
        return step

    # ---------- Full forward ----------
    def _forward_batch(self, token_index_list, budget_bytes=None):
        """
        Forward both layers for a list of sequences, batched over the whole list.

        The character layer runs once over all tokens of the list and the numerical layer
        once over all windows, so the number of kernel launches is independent of the
        number of sequences.

        Args:
            token_index_list (list): One integer tensor of character token indices per
                sequence. Sequences with no token are ignored.

        Returns:
            tuple: ``(seq_reps, N2_list, W_list, kept)`` where ``seq_reps`` has shape
            [B_eff, m2], ``N2_list[i]`` has shape [T2_i, m2], ``W_list[i]`` has shape
            [T2_i, vec_dim2], and ``kept`` gives the positions in ``token_index_list``
            that produced at least one window, in the same order as the batch rows.
        """
        device = self.device
        has_tokens = [i for i, t in enumerate(token_index_list) if len(t) > 0]
        if not has_tokens:
            return (torch.zeros(0, self.m2, device=device), [], [], [])

        ids = [token_index_list[i] for i in has_tokens]
        counts = torch.tensor([len(t) for t in ids], dtype=torch.long, device=device)
        flat_ids = torch.cat(ids)
        n_tokens = flat_ids.numel()

        # Per-token position index inside its own sequence: 0 .. T1_i - 1.
        starts = torch.cumsum(counts, dim=0) - counts
        flat_k = (torch.arange(n_tokens, device=device, dtype=torch.long)
                  - torch.repeat_interleave(starts, counts))

        # ---------- character layer ----------
        N1 = self._char_batch_compute_Nk(flat_k, flat_ids, budget_bytes)   # [tokens, m1]
        V1 = self.proj(N1) if self.proj is not None else N1       # [total_tokens, vec_dim2]

        # ---------- window extraction, one strided view per sequence ----------
        W_all, offset = [], 0
        for c in counts.tolist():
            W_all.append(self.num_extract_vectors(V1[offset:offset + c]))
            offset += c

        valid = [j for j, w in enumerate(W_all) if w.shape[0] > 0]
        if not valid:
            return (torch.zeros(0, self.m2, device=device), [], [], [])

        W_list = [W_all[j] for j in valid]
        kept = [has_tokens[j] for j in valid]
        seg_counts = torch.tensor([w.shape[0] for w in W_list], dtype=torch.long, device=device)
        W_flat = torch.cat(W_list, dim=0)                          # [total_windows, vec_dim2]
        k_num = torch.cat([torch.arange(c, device=device, dtype=torch.long)
                           for c in seg_counts.tolist()])          # window index per window

        # ---------- numerical layer ----------
        N2_flat = self._num_batch_compute_Nk(k_num, W_flat, budget_bytes)   # [windows, m2]

        seg_index = torch.repeat_interleave(
            torch.arange(len(seg_counts), device=device, dtype=torch.long), seg_counts)
        sums = torch.zeros(len(seg_counts), self.m2, device=device, dtype=N2_flat.dtype)
        sums.index_add_(0, seg_index, N2_flat)
        seq_reps = sums / seg_counts.unsqueeze(1).to(N2_flat.dtype)

        N2_list = list(torch.split(N2_flat, seg_counts.tolist(), dim=0))
        return seq_reps, N2_list, W_list, kept

    def _forward_sequence(self, token_indices):
        """
        Forward through both layers for a single sequence (given character token indices).

        Returns:
            tuple: ``(seq_rep, N2, W)`` with shapes (m2,), (T2, m2) and (T2, vec_dim2).
            If no window is produced, the representation is a zero vector and both
            sequences are empty.
        """
        seq_reps, N2_list, W_list, kept = self._forward_batch([token_indices])
        if not kept:
            return (torch.zeros(self.m2, device=self.device),
                    torch.empty(0, self.m2, device=self.device),
                    torch.empty(0, self.vec_dim2, device=self.device))
        return seq_reps[0], N2_list[0], W_list[0]

    # ---------- Shared training engine ----------
    def _train(self, seqs, step, *, max_iters=1000, tol=1e-8, learning_rate=0.01,
               continued=False, decay_rate=1.0, print_every=10, batch_size=32,
               checkpoint_file=None, checkpoint_interval=10, tag='Train',
               report=None, checkpoint_extra=None):
        """
        Shared training engine; every training method is a thin wrapper around this.

        A task supplies only the two things that actually differ between tasks:

          * ``step(seq_reps, N2_list, W_list, valid_indices)`` turns one batch into
            ``(loss, metrics)``, where metrics is a dict of plain numbers that is summed
            over the batches of an epoch (use {} when there is nothing to count);
          * ``report(it, avg_loss, current_lr, stats)`` formats the progress line, where
            ``stats`` holds the summed metrics plus '_n', the sequences seen this epoch.

        Everything else -- the token-index cache, the batched forward scaffolding, the
        optimizer and its schedule, best-state tracking, checkpointing and early stopping
        -- lives here and is therefore identical for every task.

        Returns ``(loss_history, epoch_metrics)``: the mean loss per iteration and the list
        of per-iteration metric dicts.
        """
        if not continued:
            self.reset_parameters()

        # Pre-extract character token indices for all sequences (avoid repeated extraction).
        all_token_indices = []
        for seq in seqs:
            toks = self.char_extract_tokens(seq)
            if toks:
                idxs = torch.tensor([self.token_to_idx[tok] for tok in toks],
                                    dtype=torch.long, device=self.device)
            else:
                idxs = torch.tensor([], dtype=torch.long, device=self.device)
            all_token_indices.append(idxs)

        optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=decay_rate)

        if report is None:
            def report(it, avg_loss, current_lr, stats):
                return f"{tag} Iter {it:3d}: Loss = {avg_loss:.6e}, LR = {current_lr:.6f}"

        history, epoch_metrics = [], []
        prev_loss = float('inf')
        best_loss = float('inf')
        best_model_state = None

        for it in range(max_iters):
            total_loss = 0.0
            total_sequences = 0
            stats = {}
            indices = list(range(len(seqs)))
            random.shuffle(indices)

            for batch_start in range(0, len(indices), batch_size):
                batch_indices = indices[batch_start:batch_start + batch_size]
                seq_reps, N2_list, W_list, kept = self._forward_batch(
                    [all_token_indices[i] for i in batch_indices])
                if not kept:
                    continue
                valid_indices = [batch_indices[j] for j in kept]
                loss, batch_stats = step(seq_reps, N2_list, W_list, valid_indices)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                B_eff = len(valid_indices)
                total_loss += loss.item() * B_eff
                total_sequences += B_eff
                for name, value in batch_stats.items():
                    stats[name] = stats.get(name, 0.0) + value

            avg_loss = total_loss / total_sequences if total_sequences else 0.0
            history.append(avg_loss)
            stats['_n'] = total_sequences
            epoch_metrics.append(stats)

            if avg_loss < best_loss:
                best_loss = avg_loss
                best_model_state = copy.deepcopy(self.state_dict())

            if it % print_every == 0 or it == max_iters - 1:
                current_lr = scheduler.get_last_lr()[0]
                print(report(it, avg_loss, current_lr, stats))

            if checkpoint_file and (it % checkpoint_interval == 0 or it == max_iters - 1):
                self._save_checkpoint(checkpoint_file, it, history, optimizer, scheduler,
                                      best_loss, checkpoint_extra, epoch_metrics)

            if abs(prev_loss - avg_loss) < tol:
                print(f"Converged after {it+1} iterations.")
                if best_model_state is not None:
                    self.load_state_dict(best_model_state)
                break

            prev_loss = avg_loss
            scheduler.step()

        self._finish_training(seqs, history, optimizer, scheduler, best_loss,
                              checkpoint_file, checkpoint_extra, epoch_metrics)
        return history, epoch_metrics

    # ---------- specific training methods ----------
    def grad_train(self, seqs, t_list, max_iters=1000, tol=1e-8, learning_rate=0.01,
                   continued=False, decay_rate=1.0, print_every=10, batch_size=32,
                   checkpoint_file=None, checkpoint_interval=10):
        """
        Train the coupled model for regression without any regression head.
        The m2-dimensional numerical-layer output (the mean of N2(k) over all windows
        of a sequence) is fitted directly against the target vectors, so every target
        vector must have exactly m2 components. Meant to be paired with
        predict_t / t_generate; any regression head created earlier by reg_train is
        not used here.

        Returns:
            list: Training loss history
        """
        t_tensors = [torch.tensor(t, dtype=torch.float32, device=self.device) for t in t_list]

        def step(seq_reps, N2_list, W_list, valid_indices):
            """Sequence-mean of N2(k) regressed on the target vectors (dimension m2)."""
            batch_targets = torch.stack([t_tensors[i] for i in valid_indices], dim=0)
            loss = torch.mean((seq_reps - batch_targets) ** 2)
            return loss, {}

        history, _ = self._train(seqs, step, tag='GD', max_iters=max_iters, tol=tol,
                                 learning_rate=learning_rate, continued=continued,
                                 decay_rate=decay_rate, print_every=print_every,
                                 batch_size=batch_size, checkpoint_file=checkpoint_file,
                                 checkpoint_interval=checkpoint_interval)
        return history

    def reg_train(self, seqs, t_list, target_dim=None, max_iters=1000, tol=1e-8,
                  learning_rate=0.01, continued=False, decay_rate=1.0, print_every=10,
                  batch_size=32, checkpoint_file=None, checkpoint_interval=10):
        """
        Train the coupled model for regression using a trainable linear regression head.

        A regression head (regresser) is created if not already present, mapping from
        model dimension (self.m2) to the target dimension (target_dim). If target_dim is
        not provided, it is inferred from t_list. Meant to be paired with
        predict_r / r_generate.

        Returns:
            list: Training loss history
        """
        if target_dim is None:
            target_dim = len(t_list[0]) if t_list else self.m2
        if self.regresser is None or self.target_dim != target_dim:
            self.regresser = nn.Linear(self.m2, target_dim).to(self.device)
            self.target_dim = target_dim
            nn.init.xavier_uniform_(self.regresser.weight)
            nn.init.zeros_(self.regresser.bias)
        t_tensors = [torch.tensor(t, dtype=torch.float32, device=self.device) for t in t_list]

        def step(seq_reps, N2_list, W_list, valid_indices):
            """The objective of grad_train, pushed through the regression head."""
            pred_targets = self.regresser(seq_reps)
            batch_targets = torch.stack([t_tensors[i] for i in valid_indices], dim=0)
            loss = torch.mean((pred_targets - batch_targets) ** 2)
            return loss, {}

        history, _ = self._train(seqs, step, tag='GD', max_iters=max_iters, tol=tol,
                                 learning_rate=learning_rate, continued=continued,
                                 decay_rate=decay_rate, print_every=print_every,
                                 batch_size=batch_size, checkpoint_file=checkpoint_file,
                                 checkpoint_interval=checkpoint_interval)
        return history

    def cls_train(self, seqs, labels, num_classes, max_iters=1000, tol=1e-8,
                  learning_rate=0.01, continued=False, decay_rate=1.0, print_every=10,
                  batch_size=32, checkpoint_file=None, checkpoint_interval=10):
        """
        Train the coupled model for multi-class classification.
        Meant to be paired with predict_c / c_generate.
        """
        if self.classifier is None or self.num_classes != num_classes:
            self.classifier = nn.Linear(self.m2, num_classes).to(self.device)
            self.num_classes = num_classes
        label_tensors = torch.tensor(labels, dtype=torch.long, device=self.device)
        criterion = nn.CrossEntropyLoss()

        def step(seq_reps, N2_list, W_list, valid_indices):
            """Cross-entropy on the class logits; also counts the correct sequences."""
            logits = self.classifier(seq_reps)
            batch_labels = label_tensors[valid_indices]
            loss = criterion(logits, batch_labels)
            with torch.no_grad():
                correct = (torch.argmax(logits, dim=1) == batch_labels).sum().item()
            return loss, {'correct': correct}

        def report(it, avg_loss, current_lr, stats):
            acc = stats['correct'] / stats['_n'] if stats['_n'] else 0.0
            return (f"CLS-Train Iter {it:3d}: Loss = {avg_loss:.6e}, Acc = {acc:.4f}, "
                    f"LR = {current_lr:.6f}")

        history, _ = self._train(seqs, step, tag='CLS-Train', report=report,
                                 checkpoint_extra={'num_classes': self.num_classes},
                                 max_iters=max_iters, tol=tol,
                                 learning_rate=learning_rate, continued=continued,
                                 decay_rate=decay_rate, print_every=print_every,
                                 batch_size=batch_size, checkpoint_file=checkpoint_file,
                                 checkpoint_interval=checkpoint_interval)
        return history

    def lbl_train(self, seqs, labels, num_labels, max_iters=1000, tol=1e-8,
                  learning_rate=0.01, continued=False, decay_rate=1.0, print_every=10,
                  batch_size=32, checkpoint_file=None, checkpoint_interval=10,
                  pos_weight=None):
        """
        Train the coupled model for multi-label classification.
        Meant to be paired with predict_l / l_generate.
        """
        if self.labeller is None or self.num_labels != num_labels:
            self.labeller = nn.Linear(self.m2, num_labels).to(self.device)
            self.num_labels = num_labels
        if isinstance(labels, list):
            labels_tensor = torch.tensor(labels, dtype=torch.float32, device=self.device)
        else:
            labels_tensor = torch.as_tensor(labels, dtype=torch.float32, device=self.device)
        if pos_weight is not None:
            pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32, device=self.device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        else:
            criterion = nn.BCEWithLogitsLoss()

        def step(seq_reps, N2_list, W_list, valid_indices):
            """BCE-with-logits on the label logits; also counts the correct label entries."""
            logits = self.labeller(seq_reps)
            batch_labels = labels_tensor[valid_indices]
            loss = criterion(logits, batch_labels)
            with torch.no_grad():
                preds = (torch.sigmoid(logits) > 0.5).float()
                correct = (preds == batch_labels).sum().item()
            return loss, {'correct': correct, 'predictions': batch_labels.numel()}

        def report(it, avg_loss, current_lr, stats):
            acc = stats['correct'] / stats['predictions'] if stats['predictions'] else 0.0
            return (f"MLC-Train Iter {it:3d}: Loss = {avg_loss:.6e}, Acc = {acc:.4f}, "
                    f"LR = {current_lr:.6f}")

        loss_history, epoch_stats = self._train(seqs, step, tag='MLC-Train', report=report,
                                                max_iters=max_iters, tol=tol,
                                                learning_rate=learning_rate, continued=continued,
                                                decay_rate=decay_rate, print_every=print_every,
                                                batch_size=batch_size, checkpoint_file=checkpoint_file,
                                                checkpoint_interval=checkpoint_interval)
        acc_history = [s['correct'] / s['predictions'] if s['predictions'] else 0.0
                       for s in epoch_stats]
        return loss_history, acc_history

    def self_train(self, seqs, max_iters=100, tol=1e-6, learning_rate=0.01,
                   continued=False, decay_rate=1.0, print_every=10,
                   batch_size=32, checkpoint_file=None, checkpoint_interval=5):
        """
        Self-training by next-window prediction.

        Every numerical window is trained to predict the code of the *following* window:

            N2(k)  ~  M_num(W(k+1))

        so the numerical layer learns how the descriptor evolves along the sequence
        instead of reproducing its own input. The targets are computed once, before
        training starts, and then held fixed, which keeps the objective a well posed
        regression: the loss cannot be driven to zero by moving the target or by
        shrinking the prediction and the target together, and the representation keeps
        its rank while it is fitted. A sequence needs at least two numerical windows to
        contribute; the last window has no successor and is used only as a target.

        Meant to be paired with generate().

        Returns:
            list: Training loss history
        """
        if not continued:
            self.reset_parameters()

        # Frozen targets: the code of the window that follows each window.
        targets = [None] * len(seqs)
        with torch.no_grad():
            for i, seq in enumerate(seqs):
                toks = self.char_extract_tokens(seq)
                if not toks:
                    continue
                idx = torch.tensor([self.token_to_idx[tok] for tok in toks],
                                   dtype=torch.long, device=self.device)
                _, _, W_list, kept = self._forward_batch([idx])
                if kept:
                    targets[i] = self.M_num(W_list[0]).clone()

        def step(seq_reps, N2_list, W_list, valid_indices):
            """Squared error between N2(k) and the frozen code of window k+1."""
            total = None
            n_seq = 0
            for row, N2 in enumerate(N2_list):
                target = targets[valid_indices[row]]
                if target is None or target.shape[0] < 2 or target.shape[0] != N2.shape[0]:
                    continue
                term = torch.mean(torch.sum((N2[:-1] - target[1:]) ** 2, dim=1))
                total = term if total is None else total + term
                n_seq += 1
            if total is None:
                return torch.zeros((), device=self.device, requires_grad=True), {}
            return total / n_seq, {}

        def report(it, avg_loss, current_lr, stats):
            return f"Self-Train Iter {it:3d}: Loss = {avg_loss:.6f}, LR = {current_lr:.6f}"

        # Parameters have already been reset above when continued=False, and the targets
        # belong to the model that produced them, so the engine must not reset again.
        history, _ = self._train(seqs, step, tag='Self-Train', report=report,
                                 max_iters=max_iters, tol=tol,
                                 learning_rate=learning_rate, continued=True,
                                 decay_rate=decay_rate, print_every=print_every,
                                 batch_size=batch_size, checkpoint_file=checkpoint_file,
                                 checkpoint_interval=checkpoint_interval)
        return history

    # ---------- statistics & checkpoints ----------
    def _stats_group_tokens(self):
        """Tokens one group of the statistics pass may hold for this model dimension."""
        per_token = 12 * self.m1          # N1, V1 and the flat index of the group
        return max(1, int(self.STATS_GROUP_BYTES // per_token))

    def _compute_training_statistics(self, seqs):
        """
        Compute training statistics for reconstruction and generation.

        The mean of N2(k) over all numerical windows of all sequences is computed, and the
        average numbers of character tokens and of numerical windows per sequence are
        recorded.

        The result is stored in mean_t, which is the target of generate(), so it follows
        the mean_weight of the model: 'sequence' gives each sequence the same weight,
        which is the point that minimises the expected squared generation error and
        matches the weighting of the training objectives, while 'window' gives each
        window the same weight so that longer sequences dominate.

        The pass runs under torch.no_grad() and walks the sequences a group at a time. A
        group is bounded both in sequences and in tokens, so its activations stay inside
        STATS_GROUP_BYTES whatever the length of the sequences, and the token indices are
        kept on the host so their size never adds to the device footprint.
        """
        token_indices = []
        total_tokens = 0
        for seq in seqs:
            toks = self.char_extract_tokens(seq)
            idxs = (torch.tensor([self.token_to_idx[tok] for tok in toks], dtype=torch.long)
                    if toks else torch.empty(0, dtype=torch.long))
            token_indices.append(idxs)
            total_tokens += len(toks)

        group_tokens = self._stats_group_tokens()
        total_windows = 0
        valid_sequence_count = 0
        total_t = torch.zeros(self.m2, device=self.device)
        seq_mean_total = torch.zeros(self.m2, device=self.device)
        with torch.no_grad():
            start = 0
            while start < len(token_indices):
                stop, group_size = start, 0
                while stop < len(token_indices):
                    size = token_indices[stop].numel()
                    if stop > start and (stop - start >= self.STATS_GROUP_SEQUENCES
                                         or group_size + size > group_tokens):
                        break
                    group_size += size
                    stop += 1
                group = [t.to(self.device) for t in token_indices[start:stop]]
                _, N2_list, _, _ = self._forward_batch(group, self.STATS_CHUNK_BYTES)
                for N2 in N2_list:
                    total_t += N2.sum(dim=0)
                    total_windows += N2.shape[0]
                    seq_mean_total += N2.mean(dim=0)
                    valid_sequence_count += 1
                start = stop

        n_seq = len(seqs)
        self.mean_token_count = total_tokens / n_seq if n_seq else 0.0
        self.mean_vector_count = total_windows / n_seq if n_seq else 0.0
        if total_windows == 0:
            self.mean_t = np.zeros(self.m2)
        elif self.mean_weight == 'sequence':
            self.mean_t = (seq_mean_total / valid_sequence_count).cpu().detach().numpy()
        else:
            self.mean_t = (total_t / total_windows).cpu().detach().numpy()

    def _save_checkpoint(self, checkpoint_file, iteration, history, optimizer, scheduler,
                         best_loss, extra=None, metrics=None):
        """
        Write a training checkpoint that torch.load(..., weights_only=True) can read.
        Everything stored is a tensor or a plain scalar, so the file stays safe to load
        from an untrusted source.
        """
        checkpoint = {
            'iteration': iteration,
            'model_state_dict': self.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'history': history,
            'best_loss': best_loss
        }
        if metrics is not None:
            checkpoint['metrics'] = metrics
        if extra:
            checkpoint.update(extra)
        torch.save(checkpoint, checkpoint_file)
        print(f"Checkpoint saved at iteration {iteration}")

    def _finish_training(self, seqs, history, optimizer, scheduler, best_loss,
                         checkpoint_file, extra=None, metrics=None):
        """
        Close a training run: compute the training statistics, mark the model as trained
        and, when checkpointing is on, rewrite the checkpoint file one last time.
        """
        self._compute_training_statistics(seqs)
        self.trained = True
        if checkpoint_file:
            self._save_checkpoint(checkpoint_file, len(history) - 1, history, optimizer,
                                  scheduler, best_loss, extra, metrics)
            print("Final checkpoint saved with the complete, reconstructable state")

    # ---------- auxiliary description ----------
    def describe_char(self, seq):
        """
        Character-layer representation of a sequence.

        Args:
            seq (str): Input character sequence.

        Returns:
            numpy.ndarray of shape [T1, m1]: one N1(k) vector per character token.
        """
        toks = self.char_extract_tokens(seq)
        if not toks:
            return np.empty((0, self.m1), dtype=np.float32)
        idx = torch.tensor([self.token_to_idx[tok] for tok in toks],
                           dtype=torch.long, device=self.device)
        k = torch.arange(len(toks), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            return self._char_batch_compute_Nk(k, idx).cpu().numpy()

    def describe(self, seq):
        """
        Numerical-layer representation of a sequence.

        Args:
            seq (str): Input character sequence.

        Returns:
            numpy.ndarray of shape [T2, m2]: one N2(k) vector per numerical window.
        """
        toks = self.char_extract_tokens(seq)
        if not toks:
            return np.empty((0, self.m2), dtype=np.float32)
        idx = torch.tensor([self.token_to_idx[tok] for tok in toks],
                           dtype=torch.long, device=self.device)
        with torch.no_grad():
            _, N2_list, _, kept = self._forward_batch([idx])
        if not kept:
            return np.empty((0, self.m2), dtype=np.float32)
        return N2_list[0].cpu().numpy()

    def S(self, seq):
        """
        Cumulative sums S(l) = sum_{k<=l} N2(k) for l = 0..T2-1.

        Args:
            seq (str): Input character sequence.

        Returns:
            list of numpy.ndarray, one per window position; empty if none is produced.
        """
        N2 = self.describe(seq)
        if N2.shape[0] == 0:
            return []
        S_cum = torch.from_numpy(N2).cumsum(dim=0)
        return [s.numpy() for s in S_cum]

    # ---------- predictors ----------
    def _predict_representation(self, seq):
        """
        Compute the final sequence representation (m2,) for a character sequence.

        Runs under torch.no_grad(); returns None when the sequence yields no window.
        """
        toks = self.char_extract_tokens(seq)
        if not toks:
            return None
        idx = torch.tensor([self.token_to_idx[tok] for tok in toks],
                           dtype=torch.long, device=self.device)
        with torch.no_grad():
            seq_reps, _, _, kept = self._forward_batch([idx])
        if not kept:
            return None
        return seq_reps[0]

    def predict_t(self, seq):
        """
        Predict target vector for a sequence as the mean of N2(k) over all its numerical
        windows. This is the m2-dimensional model output produced directly by the coupled
        layers, with no regression head involved; paired with grad_train / t_generate.
        If the sequence yields no window, a zero vector of length m2 is returned.
        """
        seq_rep = self._predict_representation(seq)
        if seq_rep is None:
            return np.zeros(self.m2, dtype=np.float32)
        return seq_rep.cpu().numpy()

    def predict_r(self, seq):
        """
        Predict target vector for a sequence through the regression head.
        If a regression head (regresser) exists, the m2-dimensional model output is mapped
        to the target dimension; otherwise the original m2-dimensional model vector is
        returned. Paired with reg_train / r_generate.
        """
        seq_rep = self._predict_representation(seq)
        if seq_rep is None:
            if self.regresser is not None:
                return np.zeros(self.target_dim, dtype=np.float32)
            else:
                return np.zeros(self.m2, dtype=np.float32)
        if self.regresser is not None:
            with torch.no_grad():
                out = self.regresser(seq_rep.unsqueeze(0)).squeeze(0)
            return out.cpu().numpy()
        else:
            return seq_rep.cpu().numpy()

    def predict_c(self, seq):
        """
        Predict class label for a sequence using the classification head.
        Paired with cls_train / c_generate.

        Raises:
            ValueError: if the model has no classification head, or if the sequence yields
                no numerical window (there is nothing to classify).
        """
        if self.classifier is None:
            raise ValueError("Model must be trained first for classification")
        seq_rep = self._predict_representation(seq)
        if seq_rep is None:
            raise ValueError("Sequence yields no numerical window and cannot be classified")
        with torch.no_grad():
            logits = self.classifier(seq_rep.unsqueeze(0))
            probabilities = torch.softmax(logits, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
        return predicted_class, probabilities[0].cpu().numpy()

    def predict_l(self, seq, threshold=0.5):
        """
        Predict multi-label classification for a sequence.
        Paired with lbl_train / l_generate.

        Raises:
            ValueError: if the model has no multi-label head, or if the sequence yields no
                numerical window (there is nothing to label).
        """
        if self.labeller is None:
            raise ValueError("Model must be trained first for label prediction")
        seq_rep = self._predict_representation(seq)
        if seq_rep is None:
            raise ValueError("Sequence yields no numerical window and cannot be labelled")
        with torch.no_grad():
            logits = self.labeller(seq_rep.unsqueeze(0))
            probs = torch.sigmoid(logits).cpu().numpy()[0]
        binary_preds = (probs > threshold).astype(np.float32)
        return binary_preds, probs

    def D(self, seqs, t_list):
        """
        Compute mean squared deviation D across sequences:
        D = average over all numerical windows of (N2(k) - t_seq)^2.
        """
        total_per_position = []
        with torch.no_grad():
            for seq, t in zip(seqs, t_list):
                toks = self.char_extract_tokens(seq)
                if not toks:
                    continue
                idx = torch.tensor([self.token_to_idx[tok] for tok in toks],
                                   dtype=torch.long, device=self.device)
                _, N2_list, _, kept = self._forward_batch([idx])
                if not kept:
                    continue
                target = torch.as_tensor(t, dtype=torch.float32, device=self.device)
                total_per_position.append(torch.sum((N2_list[0] - target) ** 2, dim=1))
        if not total_per_position:
            return 0.0
        return torch.cat(total_per_position).mean().item()

    def d(self, seq, t):
        """Compute pattern deviation value (d) for a single sequence."""
        return self.D([seq], [t])

    # ==================================================================
    # Sequence generation
    # ==================================================================
    def _num_tokens_for_length_char(self, L, step):
        """Number of character tokens extract_tokens would produce for a sequence of length L."""
        if L < self.char_rank:
            return 0
        if self.char_mode == 'linear':
            return L - self.char_rank + 1
        return (L - self.char_rank) // step + 1

    def _generate_sequence_coupled(self, L, scorer, tau=0.0):
        """
        Shared generation engine used by all *_generate methods.

        The character sequence is built token by token using the same tokenization rule
        as char_extract_tokens, and the overlap between adjacent character tokens (when
        step < rank) is respected.

        Every position is decided by the model on the sequence representation rather than
        on a single window, so the greedy choice follows the objective predict_t reports:

          * position p belongs to the window that starts at (p // step_num) * step_num;
          * while that window is still incomplete, its rank_op is applied to the vectors
            available so far, so the candidate is always well defined; once the window is
            complete the term is exactly the N2(k) the training objective uses;
          * a candidate is scored on the mean of N2 over the windows already completed plus
            this candidate's window, i.e. the running sequence representation;
          * positions that no window covers (only possible when step_num > rank_num) are
            scored as the first element of the next window.

        The character layer is evaluated incrementally: N1(p) depends only on the token at
        position p and on p, so every chosen token contributes one cached vector and each
        candidate costs a single row of the basis expansion rather than a rebuild of the
        whole prefix.

        Args:
            L (int): desired character sequence length.
            scorer (callable): scorer(rep) -> 1-D tensor of scores, where rep has shape
                [num_candidates, m2] and holds, for every candidate, the mean of N2 over the
                completed windows of the sequence plus that candidate's window. Higher is
                better.
            tau (float): temperature for stochastic sampling; tau=0 is deterministic
                (argmax); tau>0 samples from softmax(scores / tau).

        Returns:
            str: the generated character sequence of length L.
        """
        if not self.trained:
            raise RuntimeError("Model must be trained first")
        if self.char_rank_mode == 'pad':
            raise ValueError("generation is not applicable to rank_mode='pad'")
        if tau < 0:
            raise ValueError("Temperature must be non-negative")
        if L <= 0:
            return ""

        step_char = self._resolve_step_char()
        T1 = self._num_tokens_for_length_char(L, step_char)
        if T1 <= 0:
            return ''.join(random.choices(self.charset, k=L))

        step_num = self._resolve_step_num()
        chars = [None] * L
        v1_rows = []          # projected character-layer vectors of the tokens chosen so far
        n2_sum = torch.zeros(self.m2, device=self.device)   # sum of the completed N2(k)
        n2_count = 0                                        # number of completed windows

        with torch.no_grad():
            for p in range(T1):
                start = p * step_char
                prefix_len = 0 if p == 0 else max(0, self.char_rank - step_char)
                if prefix_len > 0:
                    prefix = ''.join(chars[start:start + prefix_len])
                    if any(ch is None for ch in chars[start:start + prefix_len]):
                        raise RuntimeError("Internal error: overlapping characters are not set")
                    candidates = [tok for tok in self.tokens if tok.startswith(prefix)]
                else:
                    candidates = self.tokens

                if not candidates:
                    raise RuntimeError("No candidate token found for the given prefix")

                n_cand = len(candidates)
                cand_idx = torch.tensor([self.token_to_idx[tok] for tok in candidates],
                                        dtype=torch.long, device=self.device)
                k_char = torch.full((n_cand,), p, dtype=torch.long, device=self.device)
                N1 = self._char_batch_compute_Nk(k_char, cand_idx)      # [C, m1]
                V1_cand = self.proj(N1) if self.proj is not None else N1

                # Window under construction: the one covering position p.
                w = p // step_num
                s = w * step_num
                if s + self.rank2 <= p:                                 # gap: step_num > rank2
                    w, s = p // step_num + 1, p

                if s < p:
                    prior = torch.stack(v1_rows[s:p], dim=0)            # [p-s, vec_dim2]
                    windows = torch.cat([prior.unsqueeze(0).expand(n_cand, -1, -1),
                                         V1_cand.unsqueeze(1)], dim=1)
                else:
                    windows = V1_cand.unsqueeze(1)                      # [C, 1, vec_dim2]

                W = self._apply_op_num(windows)                         # [C, vec_dim2]
                k_num = torch.full((n_cand,), w, dtype=torch.long, device=self.device)
                N2 = self._num_batch_compute_Nk(k_num, W)               # [C, m2]
                rep = (n2_sum.unsqueeze(0) + N2) / (n2_count + 1)       # [C, m2]
                scores = scorer(rep)

                if tau == 0:
                    best_idx = int(torch.argmax(scores).item())
                else:
                    adj = scores - scores.max()
                    probs = torch.softmax(adj / tau, dim=0).detach().cpu().numpy()
                    best_idx = random.choices(range(n_cand), weights=probs, k=1)[0]
                chosen_tok = candidates[best_idx]

                # A window joins the sequence representation once it holds rank2 vectors.
                if p - s + 1 == self.rank2:
                    n2_sum = n2_sum + N2[best_idx]
                    n2_count += 1

                v1_rows.append(V1_cand[best_idx])
                for i, ch in enumerate(chosen_tok):
                    pos = start + i
                    if pos < L:
                        chars[pos] = ch

        for i in range(L):
            if chars[i] is None:
                chars[i] = random.choice(self.charset)

        return ''.join(chars)

    def generate(self, L, tau=0.0):
        """
        Reconstruct / generate a character sequence of length L after self_train.
        The global training mean_t is used as the reconstruction target for every
        numerical window. rank_mode must not be 'pad'.
        """
        if not self.trained:
            raise RuntimeError("Model must be trained first")
        target_tensor = torch.tensor(self.mean_t, dtype=torch.float32, device=self.device)

        def scorer(rep):
            return -torch.sum((rep - target_tensor) ** 2, dim=1)

        return self._generate_sequence_coupled(L, scorer, tau=tau)

    def t_generate(self, L, tau=0.0, t=None):
        """
        Generate a character sequence of length L after grad_train by matching the
        target vector t. If t is None, the global mean_t is used (equivalent to generate).
        t must have length m2.
        """
        if not self.trained:
            raise RuntimeError("Model must be trained first")
        if t is None:
            target = self.mean_t
        else:
            target = np.asarray(t, dtype=np.float32).flatten()
        if target.size != self.m2:
            raise ValueError(f"Target vector must have {self.m2} elements, got {target.size}")
        target_tensor = torch.tensor(target, dtype=torch.float32, device=self.device)

        def scorer(rep):
            return -torch.sum((rep - target_tensor) ** 2, dim=1)

        return self._generate_sequence_coupled(L, scorer, tau=tau)

    def r_generate(self, L, r, tau=0.0):
        """
        Generate a character sequence of length L after reg_train by matching the
        target vector r through the regression head. r must have length self.target_dim.
        """
        if not self.trained:
            raise RuntimeError("Model must be trained first")
        if self.regresser is None:
            raise ValueError("No regression head found; train with reg_train first")
        target = np.asarray(r, dtype=np.float32).flatten()
        if target.size != self.target_dim:
            raise ValueError(
                f"Target r must have {self.target_dim} elements, got {target.size}")
        target_tensor = torch.tensor(target, dtype=torch.float32, device=self.device)

        def scorer(rep):
            preds = self.regresser(rep)
            return -torch.sum((preds - target_tensor) ** 2, dim=1)

        return self._generate_sequence_coupled(L, scorer, tau=tau)

    def c_generate(self, L, c, tau=0.0):
        """
        Generate a character sequence of length L after cls_train for a given class c.
        """
        if not self.trained:
            raise RuntimeError("Model must be trained first")
        if self.classifier is None:
            raise ValueError("No classifier found; train with cls_train first")
        if not (0 <= c < self.num_classes):
            raise ValueError(f"Class c must be in [0, {self.num_classes}), got {c}")

        def scorer(rep):
            return self.classifier(rep)[:, c]

        return self._generate_sequence_coupled(L, scorer, tau=tau)

    def l_generate(self, L, l, tau=0.0):
        """
        Generate a character sequence of length L after lbl_train for a target
        multi-label vector l. l must have length self.num_labels.
        """
        if not self.trained:
            raise RuntimeError("Model must be trained first")
        if self.labeller is None:
            raise ValueError("No labeller found; train with lbl_train first")
        target = np.asarray(l, dtype=np.float32).flatten()
        if target.size != self.num_labels:
            raise ValueError(
                f"Target l must have {self.num_labels} elements, got {target.size}")
        target_tensor = torch.tensor(target, dtype=torch.float32, device=self.device)

        def scorer(rep):
            probs = torch.sigmoid(self.labeller(rep))
            return -torch.sum((probs - target_tensor) ** 2, dim=1)

        return self._generate_sequence_coupled(L, scorer, tau=tau)

    # ---------- persistence ----------
    def save(self, filename):
        """Save model state to file."""
        torch.save(self.state_dict(), filename)
        print(f"Model saved to {filename}")

    def load(self, filename):
        """
        Load a model from file, accepting either format this class writes:

          * a plain state dict, as written by save();
          * a training checkpoint, as written by the training methods through
            checkpoint_file, whose state is taken from its 'model_state_dict'.

        The three prediction heads (regresser / classifier / labeller) are created
        lazily, so any head carried by the file but missing here is rebuilt first.
        The optional inter-layer projection is rebuilt whenever the file carries one whose
        shape differs from the current one.
        The file is always read with weights_only=True: everything written is a tensor
        or a plain scalar, which keeps loading an untrusted file safe.
        """
        state_dict = torch.load(filename, map_location=self.device, weights_only=True)
        if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']

        # Rebuild every lazily created head whose parameters the file carries
        for head, dim_attr in (('regresser', 'target_dim'),
                               ('classifier', 'num_classes'),
                               ('labeller', 'num_labels')):
            weight = state_dict.get(f'{head}.weight')
            if weight is None:
                continue
            out_dim = weight.shape[0]
            if getattr(self, head) is None or getattr(self, dim_attr) != out_dim:
                in_dim = self.m2
                setattr(self, head, nn.Linear(in_dim, out_dim).to(self.device))
                setattr(self, dim_attr, out_dim)

        # Rebuild the projection if the file contains one of a different shape
        if 'proj.weight' in state_dict:
            w = state_dict['proj.weight']
            if self.proj is None or tuple(self.proj.weight.shape) != tuple(w.shape):
                self.proj = nn.Linear(w.shape[1], w.shape[0],
                                      bias='proj.bias' in state_dict).to(self.device)

        self.load_state_dict(state_dict)
        print(f"Model loaded from {filename}")
        return self


# === Example Usage ===
if __name__ == "__main__":
    from statistics import correlation

    print("=" * 50)
    print("Coupled Dual Descriptor TS-TS - PyTorch GPU Accelerated Version")
    print("Character layer -> Numerical layer with optional projection")
    print("Two interchangeable regression schemes:")
    print("  (a) grad_train + predict_t / t_generate  (no regression head)")
    print("  (b) reg_train  + predict_r / r_generate  (with a regression head)")
    print("=" * 50)

    torch.manual_seed(11)
    random.seed(11)
    np.random.seed(11)

    charset = ['A', 'C', 'G', 'T']
    # Character layer settings
    char_vec_dim = 8
    char_num_basis = 6
    char_rank = 4
    char_user_step = 3
    # Numerical layer settings
    num_vec_dim = 8
    num_num_basis = 4
    num_rank = 2
    num_user_step = 2

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # =====================================================================
    # grad_train + predict_t + t_generate (no regression head)
    # =====================================================================
    print("\n" + "=" * 50)
    print("grad_train + predict_t + t_generate (no regression head)")
    print("=" * 50)

    dd_grad = CoupledDualDescriptorTsTs(
        charset,
        char_rank=char_rank, char_vec_dim=char_vec_dim, char_num_basis=char_num_basis,
        char_mode='nonlinear', char_user_step=char_user_step, char_rank_mode='drop',
        num_rank=num_rank, num_rank_op='avg', num_rank_mode='drop',
        num_vec_dim=num_vec_dim, num_num_basis=num_num_basis,
        num_mode='nonlinear', num_user_step=num_user_step,
        device=device
    )

    print(f"\nUsing device: {dd_grad.device}")
    print(f"Number of character tokens: {len(dd_grad.tokens)}")
    print(f"Character layer output dimension m1 = {dd_grad.m1}")
    print(f"Numerical layer input/output dimension m2 = {dd_grad.m2}")
    print(f"Inter-layer projection: {'yes' if dd_grad.proj is not None else 'no'}")
    print(f"Basis chunk budget: {dd_grad.NK_CHUNK_BYTES / 2 ** 20:.0f} MiB "
          f"({dd_grad._chunk(dd_grad.m1, dd_grad.o1)} character tokens, "
          f"{dd_grad._chunk(dd_grad.m2, dd_grad.o2)} numerical windows)")

    seqs_grad, t_list_grad = [], []
    for _ in range(100):
        L = random.randint(200, 300)
        seqs_grad.append(''.join(random.choices(charset, k=L)))
        t_list_grad.append([random.uniform(-1.0, 1.0) for _ in range(dd_grad.m2)])

    print("\n" + "=" * 50)
    print("Starting Gradient Descent Training (no regression head, grad_train)")
    print("=" * 50)
    dd_grad.grad_train(seqs_grad, t_list_grad, max_iters=100, tol=1e-9,
                       learning_rate=0.1, decay_rate=0.99, batch_size=64)

    t_pred_grad = dd_grad.predict_t(seqs_grad[0])
    print(f"\nPredicted t for first sequence (predict_t): "
          f"{[round(float(x), 4) for x in t_pred_grad]}")

    pred_t_list_grad = [dd_grad.predict_t(seq) for seq in seqs_grad]
    corr_sum_grad = 0.0
    for i in range(dd_grad.m2):
        actu_t = [t_vec[i] for t_vec in t_list_grad]
        pred_t = [t_vec[i] for t_vec in pred_t_list_grad]
        corr = correlation(actu_t, pred_t)
        print(f"Dimension {i} prediction correlation: {corr:.4f}")
        corr_sum_grad += corr
    corr_avg_grad = corr_sum_grad / dd_grad.m2
    print(f"Average correlation: {corr_avg_grad:.4f}")

    # t_generate: default target is the global mean_t; also demo an explicit target vector
    print("\n--- t_generate with the global mean_t (default) ---")
    seq_t_default = dd_grad.t_generate(L=100, tau=0.0)
    print("Deterministic (tau=0):   ", seq_t_default[:50] + "...")
    seq_t_rand = dd_grad.t_generate(L=100, tau=0.5)
    print("Stochastic  (tau=0.5):   ", seq_t_rand[:50] + "...")

    print("\n--- t_generate with an explicit target vector ---")
    my_target = [random.uniform(-1.0, 1.0) for _ in range(dd_grad.m2)]
    seq_t_target = dd_grad.t_generate(L=100, tau=0.0, t=my_target)
    print("Deterministic (tau=0):   ", seq_t_target[:50] + "...")
    seq_t_target_rand = dd_grad.t_generate(L=100, tau=0.5, t=my_target)
    print("Stochastic  (tau=0.5):   ", seq_t_target_rand[:50] + "...")

    # =====================================================================
    # Auxiliary description of the intermediate representations
    # =====================================================================
    print("\n" + "=" * 50)
    print("Auxiliary description: describe_char / describe / S")
    print("=" * 50)

    probe = seqs_grad[1]
    N1_probe = dd_grad.describe_char(probe)
    N2_probe = dd_grad.describe(probe)
    S_probe = dd_grad.S(probe)
    print(f"\nProbe sequence (first 50 chars): {probe[:50]}...")
    print(f"Character tokens T1 = {N1_probe.shape[0]}, "
          f"N1(k) shape = {N1_probe.shape}, m1 = {dd_grad.m1}")
    print(f"Numerical windows T2 = {N2_probe.shape[0]}, "
          f"N2(k) shape = {N2_probe.shape}, m2 = {dd_grad.m2}")
    print(f"N1(0) = {[round(float(x), 4) for x in N1_probe[0]]}")
    print(f"N2(0) = {[round(float(x), 4) for x in N2_probe[0]]}")
    print(f"mean_t = {[round(float(x), 4) for x in dd_grad.mean_t]}")
    print(f"pattern deviation D = {dd_grad.D([probe], [t_list_grad[1]]):.6e}")
    rep_dev = float(np.mean((dd_grad.predict_t(probe) - np.asarray(t_list_grad[1])) ** 2))
    print(f"representational deviation ||predict_t - t||^2 / m2 = {rep_dev:.6e}")
    print(f"Cumulative sums S(l) available for {len(S_probe)} positions; "
          f"S(last)[:4] = {[round(float(x), 4) for x in S_probe[-1][:4]]}")
    print(f"Average tokens per sequence = {dd_grad.mean_token_count:.2f}, "
          f"average windows per sequence = {dd_grad.mean_vector_count:.2f}")

    # =====================================================================
    # reg_train + predict_r + r_generate (with a linear regression head)
    # =====================================================================
    print("\n" + "=" * 50)
    print("reg_train + predict_r + r_generate (with a regression head)")
    print("=" * 50)

    dd = CoupledDualDescriptorTsTs(
        charset,
        char_rank=char_rank, char_vec_dim=char_vec_dim, char_num_basis=char_num_basis,
        char_mode='nonlinear', char_user_step=char_user_step, char_rank_mode='drop',
        num_rank=num_rank, num_rank_op='avg', num_rank_mode='drop',
        num_vec_dim=num_vec_dim, num_num_basis=num_num_basis,
        num_mode='nonlinear', num_user_step=num_user_step,
        device=device
    )

    print(f"\nUsing device: {dd.device}")
    print(f"Number of character tokens: {len(dd.tokens)}")
    print(f"m1 = {dd.m1}, m2 = {dd.m2}")

    seqs, t_list = [], []
    for _ in range(100):
        L = random.randint(200, 300)
        seq = ''.join(random.choices(charset, k=L))
        seqs.append(seq)
        t_list.append([random.uniform(-1.0, 1.0) for _ in range(dd.m2)])

    print("\n" + "=" * 50)
    print("Starting Gradient Descent Training (regression head, reg_train)")
    print("=" * 50)
    dd.reg_train(seqs, t_list, max_iters=100, tol=1e-9, learning_rate=0.1,
                 decay_rate=0.99, batch_size=64)

    aseq = seqs[0]
    t_pred = dd.predict_r(aseq)
    print(f"\nPredicted t for first sequence (predict_r): "
          f"{[round(float(x), 4) for x in t_pred]}")

    pred_t_list = [dd.predict_r(seq) for seq in seqs]
    corr_sum = 0.0
    for i in range(dd.m2):
        actu_t = [t_vec[i] for t_vec in t_list]
        pred_t = [t_vec[i] for t_vec in pred_t_list]
        corr = correlation(actu_t, pred_t)
        print(f"Dimension {i} prediction correlation: {corr:.4f}")
        corr_sum += corr
    corr_avg = corr_sum / dd.m2
    print(f"Average correlation: {corr_avg:.4f}")

    # r_generate: the target r is a required argument, distinct from t_generate.
    print("\n--- r_generate with an explicit target r (target_dim-dimensional) ---")
    my_r = [random.uniform(-1.0, 1.0) for _ in range(dd.target_dim)]
    seq_r_target = dd.r_generate(L=100, r=my_r, tau=0.0)
    print("Deterministic (tau=0):   ", seq_r_target[:50] + "...")
    seq_r_target_rand = dd.r_generate(L=100, r=my_r, tau=0.5)
    print("Stochastic  (tau=0.5):   ", seq_r_target_rand[:50] + "...")

    # =====================================================================
    # Classification task + c_generate
    # =====================================================================
    print("\n" + "=" * 50)
    print("Classification Task")
    print("=" * 50)

    num_classes = 3
    class_seqs = []
    class_labels = []
    for class_id in range(num_classes):
        for _ in range(50):
            L = random.randint(150, 250)
            if class_id == 0:
                seq = ''.join(random.choices(['A', 'C', 'G', 'T'], weights=[0.6, 0.1, 0.1, 0.2], k=L))
            elif class_id == 1:
                seq = ''.join(random.choices(['A', 'C', 'G', 'T'], weights=[0.1, 0.4, 0.4, 0.1], k=L))
            else:
                seq = ''.join(random.choices(['A', 'C', 'G', 'T'], k=L))
            class_seqs.append(seq)
            class_labels.append(class_id)

    dd_cls = CoupledDualDescriptorTsTs(
        charset,
        char_rank=char_rank, char_vec_dim=char_vec_dim, char_num_basis=char_num_basis,
        char_mode='nonlinear', char_user_step=char_user_step, char_rank_mode='drop',
        num_rank=num_rank, num_rank_op='avg', num_rank_mode='drop',
        num_vec_dim=num_vec_dim, num_num_basis=num_num_basis,
        num_mode='nonlinear', num_user_step=num_user_step,
        device=device
    )

    print("\n" + "=" * 50)
    print("Starting Classification Training")
    print("=" * 50)
    dd_cls.cls_train(class_seqs, class_labels, num_classes,
                     max_iters=50, tol=1e-8, learning_rate=0.05,
                     decay_rate=0.99, batch_size=32, print_every=1)

    print("\n" + "=" * 50)
    print("Prediction results")
    print("=" * 50)

    correct = 0
    for seq, true_label in zip(class_seqs, class_labels):
        pred_class, _ = dd_cls.predict_c(seq)
        if pred_class == true_label:
            correct += 1
    accuracy = correct / len(class_seqs)
    print(f"Accuracy: {accuracy:.4f} ({correct}/{len(class_seqs)})")

    print("\nExample predictions:")
    for i in range(min(5, len(class_seqs))):
        pred_class, probs = dd_cls.predict_c(class_seqs[i])
        print(f"Seq {i+1}: True={class_labels[i]}, Pred={pred_class}, "
              f"Probs={[f'{p:.3f}' for p in probs]}")

    # c_generate: one sequence per class; the target class is required.
    print("\n" + "=" * 50)
    print("c_generate: generate sequences for each class")
    print("=" * 50)
    for c in range(num_classes):
        seq_c = dd_cls.c_generate(L=120, c=c, tau=0.0)
        print(f"Class {c} (tau=0):   ", seq_c[:50] + "...")
        seq_c_rand = dd_cls.c_generate(L=120, c=c, tau=0.5)
        print(f"Class {c} (tau=0.5): ", seq_c_rand[:50] + "...")

    # =====================================================================
    # Multi-label classification + l_generate
    # =====================================================================
    print("\n\n" + "=" * 50)
    print("Multi-Label Classification Model")
    print("=" * 50)

    num_labels = 4
    label_seqs = []
    labels = []
    for _ in range(100):
        L = random.randint(200, 300)
        seq = ''.join(random.choices(charset, k=L))
        label_seqs.append(seq)
        label_vec = [random.random() > 0.7 for _ in range(num_labels)]
        labels.append([1.0 if x else 0.0 for x in label_vec])

    dd_lbl = CoupledDualDescriptorTsTs(
        charset,
        char_rank=char_rank, char_vec_dim=char_vec_dim, char_num_basis=char_num_basis,
        char_mode='nonlinear', char_user_step=char_user_step, char_rank_mode='drop',
        num_rank=num_rank, num_rank_op='avg', num_rank_mode='drop',
        num_vec_dim=num_vec_dim, num_num_basis=num_num_basis,
        num_mode='nonlinear', num_user_step=num_user_step,
        device=device
    )

    print("\n" + "=" * 50)
    print("Starting Gradient Descent Training for Multi-Label Classification")
    print("=" * 50)

    loss_history, acc_history = dd_lbl.lbl_train(
        label_seqs, labels, num_labels,
        max_iters=50, tol=1e-16, learning_rate=0.05,
        decay_rate=0.99, print_every=10, batch_size=32
    )

    print(f"\nFinal training loss: {loss_history[-1]:.6f}")
    print(f"Final training accuracy: {acc_history[-1]:.4f}")

    print("\n" + "=" * 50)
    print("Prediction Results")
    print("=" * 50)

    all_correct = 0
    total = 0
    for seq, true_labels in zip(label_seqs, labels):
        pred_binary, pred_probs = dd_lbl.predict_l(seq, threshold=0.5)
        true_labels_np = np.array(true_labels)
        correct = np.all(pred_binary == true_labels_np)
        all_correct += correct
        total += 1
        if total <= 3:
            print(f"\nSequence {total}:")
            print(f"True labels: {true_labels_np}")
            print(f"Predicted binary: {pred_binary}")
            print(f"Predicted probabilities: {[f'{p:.4f}' for p in pred_probs]}")
            print(f"Correct: {correct}")

    accuracy = all_correct / total if total > 0 else 0.0
    print(f"\nOverall prediction accuracy: {accuracy:.4f} ({all_correct}/{total} sequences)")

    print("\n" + "=" * 50)
    print("Label Prediction Example")
    print("=" * 50)

    test_seq = "".join(random.choices(charset, k=250))
    print(f"Test sequence (first 50 chars): {test_seq[:50]}...")
    binary_pred, probs_pred = dd_lbl.predict_l(test_seq, threshold=0.5)
    print(f"\nPredicted binary labels: {binary_pred}")
    print(f"Predicted probabilities: {[f'{p:.4f}' for p in probs_pred]}")

    label_names = ["Function_A", "Function_B", "Function_C", "Function_D"]
    print("\nLabel interpretation:")
    for i, (binary, prob) in enumerate(zip(binary_pred, probs_pred)):
        status = "ACTIVE" if binary > 0.5 else "INACTIVE"
        print(f"  {label_names[i]}: {status} (confidence: {prob:.4f})")

    # l_generate: the target multi-label vector is required.
    print("\n" + "=" * 50)
    print("l_generate: generate a sequence for a target multi-label vector")
    print("=" * 50)
    target_l_1 = [1.0, 0.0, 1.0, 0.0]
    target_l_2 = [0.0, 1.0, 0.0, 1.0]
    for target_l in (target_l_1, target_l_2):
        seq_l = dd_lbl.l_generate(L=150, l=target_l, tau=0.0)
        print(f"Target l={target_l} (tau=0):   ", seq_l[:50] + "...")
        seq_l_rand = dd_lbl.l_generate(L=150, l=target_l, tau=0.5)
        print(f"Target l={target_l} (tau=0.5): ", seq_l_rand[:50] + "...")
        # Verify that the generated sequence is classified towards the target
        pred_binary, pred_probs = dd_lbl.predict_l(seq_l, threshold=0.5)
        print(f"  -> predicted labels on generated seq: {pred_binary}")
        print(f"  -> predicted probs:                    "
              f"{[f'{p:.4f}' for p in pred_probs]}")

    # =====================================================================
    # Self-Training + generate
    # =====================================================================
    print("\n" + "=" * 50)
    print("Self-Training Example")
    print("=" * 50)

    dd_self = CoupledDualDescriptorTsTs(
        charset,
        char_rank=char_rank, char_vec_dim=char_vec_dim, char_num_basis=char_num_basis,
        char_mode='nonlinear', char_user_step=char_user_step, char_rank_mode='drop',
        num_rank=num_rank, num_rank_op='avg', num_rank_mode='drop',
        num_vec_dim=num_vec_dim, num_num_basis=num_num_basis,
        num_mode='nonlinear', num_user_step=num_user_step,
        device=device
    )

    self_seqs = []
    for _ in range(10):
        L = random.randint(200, 300)
        self_seqs.append(''.join(random.choices(charset, k=L)))

    print("\nTraining by next-window prediction:")
    dd_self.self_train(self_seqs, max_iters=50, tol=1e-8, learning_rate=0.01, batch_size=32)

    print("\nGenerated sequences from model (generate method):")
    for i in range(2):
        gen_seq = dd_self.generate(100, tau=0.2)
        print(f"Sequence {i+1}: {gen_seq[:50]}...")

    # =====================================================================
    # reg_train with a target dimension different from m, plus r_generate
    # =====================================================================
    print("\n" + "=" * 50)
    print("reg_train + r_generate with a different target dimension")
    print("=" * 50)

    target_dim_diff = 5
    print(f"Model dimension (m2) = {num_vec_dim}, target dimension = {target_dim_diff}")

    dd_reg_diff = CoupledDualDescriptorTsTs(
        charset,
        char_rank=char_rank, char_vec_dim=char_vec_dim, char_num_basis=char_num_basis,
        char_mode='nonlinear', char_user_step=char_user_step, char_rank_mode='drop',
        num_rank=num_rank, num_rank_op='avg', num_rank_mode='drop',
        num_vec_dim=num_vec_dim, num_num_basis=num_num_basis,
        num_mode='nonlinear', num_user_step=num_user_step,
        device=device
    )

    t_list_diff = []
    for _ in range(100):
        t_list_diff.append([random.uniform(-1.0, 1.0) for _ in range(target_dim_diff)])

    print("\nTraining regression with target_dim =", target_dim_diff)
    dd_reg_diff.reg_train(seqs, t_list_diff, target_dim=target_dim_diff,
                          max_iters=100, tol=1e-9, learning_rate=0.1,
                          decay_rate=0.99, batch_size=64, print_every=20)

    pred_t_diff = [dd_reg_diff.predict_r(seq) for seq in seqs]
    corr_sum_diff = 0.0
    for i in range(target_dim_diff):
        actu = [t[i] for t in t_list_diff]
        pred = [p[i] for p in pred_t_diff]
        corr = correlation(actu, pred)
        print(f"Dimension {i} prediction correlation: {corr:.4f}")
        corr_sum_diff += corr
    corr_avg_diff = corr_sum_diff / target_dim_diff
    print(f"Average correlation (target_dim={target_dim_diff}): {corr_avg_diff:.4f}")

    # r_generate with a target dimension different from m
    print("\n--- r_generate with a target_dim_diff-dimensional r ---")
    my_r_diff = [random.uniform(-1.0, 1.0) for _ in range(target_dim_diff)]
    seq_r_diff = dd_reg_diff.r_generate(L=120, r=my_r_diff, tau=0.0)
    print("Deterministic (tau=0):   ", seq_r_diff[:50] + "...")
    seq_r_diff_rand = dd_reg_diff.r_generate(L=120, r=my_r_diff, tau=0.5)
    print("Stochastic  (tau=0.5):   ", seq_r_diff_rand[:50] + "...")

    print("\nAll tests completed successfully!")
