"""Unit tests for Phase 1 Transformer internals.  Run: pytest phase1_transformers/tests -q"""
import math

import pytest
import torch

from phase1_transformers.models.attention import MultiHeadAttention, scaled_dot_product_attention
from phase1_transformers.models.decoder_only import DecoderLM
from phase1_transformers.models.encoder_decoder import Seq2SeqTransformer
from phase1_transformers.models.encoder_only import EncoderClassifier
from phase1_transformers.models.masks import causal_mask, decoder_self_mask, padding_mask
from phase1_transformers.models.positional import SinusoidalPositionalEncoding
from phase1_transformers.tokenization import BOS, EOS, PAD, WordTokenizer

V, B, T = 50, 3, 10
CFG = dict(d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0, max_seq_len=32)


def ids_with_padding():
    x = torch.randint(5, V, (B, T))
    x[0, 7:] = PAD           # first sequence has 3 pad tokens
    return x


def test_sdpa_matches_manual_softmax():
    torch.manual_seed(0)
    q, k, v = torch.randn(1, 1, 4, 8), torch.randn(1, 1, 5, 8), torch.randn(1, 1, 5, 8)
    out, w = scaled_dot_product_attention(q, k, v)
    ref_w = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(8), -1)
    assert torch.allclose(w, ref_w, atol=1e-6)
    assert torch.allclose(out, ref_w @ v, atol=1e-6)
    assert torch.allclose(w.sum(-1), torch.ones(1, 1, 4))


def test_mha_shapes_and_head_split():
    mha = MultiHeadAttention(32, 4, 0.0)
    x, mem = torch.randn(B, T, 32), torch.randn(B, 7, 32)
    assert mha(x, x).shape == (B, T, 32)
    assert mha(x, mem).shape == (B, T, 32)               # cross-attention: T_q != T_k
    assert mha.last_attn.shape == (B, 4, T, 7)
    with pytest.raises(ValueError):
        MultiHeadAttention(30, 4)


def test_causal_mask_is_lower_triangular():
    m = causal_mask(5)[0, 0]
    assert m.shape == (5, 5)
    assert torch.equal(m, torch.tril(torch.ones(5, 5, dtype=torch.bool)))


def test_padding_mask_blocks_pad_keys():
    x = ids_with_padding()
    pm = padding_mask(x)
    assert pm.shape == (B, 1, 1, T)
    assert not pm[0, 0, 0, 7:].any() and pm[0, 0, 0, :7].all()
    mha = MultiHeadAttention(32, 4, 0.0)
    h = torch.randn(B, T, 32)
    mha(h, h, pm)
    assert torch.all(mha.last_attn[0, :, :, 7:] == 0)   # no weight on <pad> keys


def test_decoder_mask_combines_causal_and_padding():
    x = ids_with_padding()
    m = decoder_self_mask(x)
    assert m.shape == (B, 1, T, T)
    assert not m[1, 0, 2, 3]          # future position hidden
    assert not m[0, 0, 8, 7]          # pad key hidden even if in the past


def test_causal_attention_has_no_lookahead():
    """Changing a future token must not change earlier outputs of the decoder."""
    torch.manual_seed(0)
    model = DecoderLM(V, **CFG).eval()
    x = torch.randint(5, V, (1, T))
    y = x.clone()
    y[0, -1] = (x[0, -1] + 1) % V
    assert torch.allclose(model(x)[0, :-1], model(y)[0, :-1], atol=1e-5)


def test_padding_does_not_change_encoder_cls_output():
    torch.manual_seed(0)
    model = EncoderClassifier(V, 5, **CFG).eval()
    x = torch.randint(5, V, (1, 6))
    xp = torch.cat([x, torch.zeros(1, 4, dtype=torch.long)], 1)
    assert torch.allclose(model(x), model(xp), atol=1e-5)


def test_positional_encoding_values():
    pe = SinusoidalPositionalEncoding(16, 20)
    z = pe(torch.zeros(1, 20, 16))
    assert torch.allclose(z[0, :, 0], torch.sin(torch.arange(20).float()), atol=1e-6)
    assert torch.allclose(z[0, 0, 1::2], torch.ones(8))


def test_forward_shapes_all_variants():
    x = ids_with_padding()
    assert EncoderClassifier(V, 5, **CFG)(x).shape == (B, 5)
    assert DecoderLM(V, **CFG)(x).shape == (B, T, V)
    s2s = Seq2SeqTransformer(V, max_tgt_len=8, **CFG)
    assert s2s(x, x[:, :6]).shape == (B, 6, V)


def test_initial_loss_near_uniform():
    torch.manual_seed(0)
    lm = DecoderLM(V, **CFG)
    loss = lm.loss(torch.randint(5, V, (B, T)))
    assert abs(loss.item() - math.log(V)) < 0.5


@pytest.mark.parametrize("variant", ["enc", "dec", "s2s"])
def test_backprop_and_overfit_tiny_batch(variant):
    """Loss must drop sharply when over-fitting a single batch (proves gradients flow)."""
    torch.manual_seed(0)
    x = torch.randint(5, V, (4, 8))
    if variant == "enc":
        m = EncoderClassifier(V, 5, **CFG)
        y = torch.tensor([0, 1, 2, 3])
        f = lambda: torch.nn.functional.cross_entropy(m(x), y)
    elif variant == "dec":
        m = DecoderLM(V, **CFG)
        f = lambda: m.loss(x)
    else:
        m = Seq2SeqTransformer(V, max_tgt_len=8, **CFG)
        tgt = torch.cat([torch.full((4, 1), BOS), x[:, :5], torch.full((4, 1), EOS)], 1)
        f = lambda: m.loss(x, tgt)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    first = f().item()
    for _ in range(60):
        opt.zero_grad()
        loss = f()
        loss.backward()
        assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
        opt.step()
    assert loss.item() < 0.3 * first


def test_generation_and_greedy_decode():
    torch.manual_seed(0)
    lm = DecoderLM(V, **CFG)
    out = lm.generate(torch.tensor([[BOS, 7]]), max_new_tokens=5)
    assert out.shape[1] <= 7 and out.shape[0] == 1
    s2s = Seq2SeqTransformer(V, max_tgt_len=6, **CFG)
    ys = s2s.greedy_decode(torch.randint(5, V, (2, 8)), BOS, EOS)
    assert ys.shape[0] == 2 and ys[:, 0].eq(BOS).all() and ys.shape[1] <= 7


def test_tokenizer_roundtrip_and_specials():
    tok = WordTokenizer.train(["RISC-V vector extension.", "vector unit"], vocab_size=50, min_freq=1)
    ids = tok.encode("RISC-V vector unknownword", add_bos=True, add_eos=True)
    assert ids[0] == BOS and ids[-1] == EOS and 1 in ids     # <unk>=1
    assert tok.decode(tok.encode("vector extension.")) == "vector extension."
