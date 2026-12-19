//! The MTP layer's KV over a prefilled prompt, layer-major.
//!
//! The MTP layer pairs the target's X at position p with the token at p + 1
//! (the draft inputs are shifted by one token). Over prompt rows only its attention cache matters: the KV
//! and indexer keys come from the QSA in-projection of hc_attn's block input,
//! and nothing after attention feeds a later row. So the pass over the last
//! prefill pass's rows stops at the KV write:
//!
//! ```text
//! mtp_pre_fc        e = GemmaRMS(embed[next]), h = GemmaRMS(X) (all rows; decode kernel)
//! fc_embedding      pf_gemm over m rows; fc_hidden over 4m rows (the streams share it)
//! mtp_combine       X' = fc_hidden(h)_s + fc_embedding(e)  (decode kernel)
//! hc_attn           pf_hc (pf_hc_norm_quant, down, up) -> block_in
//! qsa.in            pf_gemm -> proj
//! qsa_prep          KV (BF16), compressed indexer keys and the key ring, per sequence of the pass
//! ```
//! The last prompt row's attention, MoE, mixer and draft head run in the
//! round's first catch-up, as after every verify.
use dgx_gpu::{args, sys};
use dgx_spec::draft::MtpKv;

use super::pfk;
use crate::{EPS, Engine, Error, HID, QSA_PROJ, Result};

/// The MTP weights the pass multiplies: (entry, strips, K, TMA box strips), as
/// the target layers' entries in `prefill_buffers`.
pub(super) fn dense_weights() -> Vec<(String, usize, usize, u32)> {
    vec![
        ("mtp.fc_embedding".into(), HID / 8, HID, 32),
        ("mtp.fc_hidden".into(), HID / 8, HID, 32),
        ("mtp.L0.hc_attn.down".into(), dgx_kernels::dense::HC_DOWN_STRIPS, crate::XW, 32),
        ("mtp.L0.hc_attn.up".into(), dgx_shapes::HC * pfk::HC_STRIPS_PER_STREAM, dgx_kernels::dense::HC_RANK, 8),
        ("mtp.L0.qsa.in".into(), dgx_kernels::dense::strips(QSA_PROJ), HID, 32),
    ]
}

impl Engine {
    /// Writes the MTP KV (sequence slot 0 of `kv`) for every row of the last
    /// finished prefill pass: row r pairs that row's X with the next token,
    /// the pass's token r + 1, or `last_token` for the pass's last row. Enqueued
    /// on the engine stream; reads the pass's X and overwrites it (with the MTP
    /// layer's input), so it runs once per pass, before the next `prefill_begin`.
    pub fn prefill_mtp_kv(&self, kv: &MtpKv, last_token: u32) -> Result<()> {
        self.prefill_mtp_kv_packed(kv, &[last_token])
    }

    /// [`prefill_mtp_kv`](Self::prefill_mtp_kv) for every sequence of the last
    /// finished pass (a packed pass: [`prefill_begin_packed`](Self::prefill_begin_packed)):
    /// `last_tokens[i]` is the token after sequence i's last row. The row-wise part
    /// runs once over all rows; the KV write runs per sequence, into its lane's
    /// MTP pages and ring (the engine's MTP page pool; the head's own KV holds one
    /// sequence only).
    pub fn prefill_mtp_kv_packed(&self, kv: &MtpKv, last_tokens: &[u32]) -> Result<()> {
        let (_, m) = self.prefill_x().ok_or_else(|| Error::Other("no finished prefill pass".into()))?;
        let pf = self.pf.as_ref().unwrap();
        if last_tokens.len() != pf.seqs.len() || (pf.seqs.len() > 1 && !self.st.mtp) {
            return Err(Error::Other(format!("MTP pass over {} sequences with {} next tokens (MTP page pool: {})", pf.seqs.len(), last_tokens.len(), self.st.mtp)));
        }
        if self.opts.ix_fp8 {
            return Err(Error::Other("the MTP pass needs BF16 indexer keys (ix_fp8 off)".into()));
        }
        if m > kv.max_rows || !pf.dense.contains_key("mtp.fc_hidden") {
            return Err(Error::Other(format!("MTP pass over {m} rows: head scratch {} rows, MTP weights mapped: {}", kv.max_rows, pf.dense.contains_key("mtp.fc_hidden"))));
        }
        let s = self.stream.raw();
        let f = |n: &std::ffi::CStr| self.module.function(n);
        let ck = |r: sys::CUresult| -> Result<()> {
            if r == sys::CUresult::CUDA_SUCCESS { Ok(()) } else { Err(Error::Other(format!("MTP pass memop: {r:?}"))) }
        };
        unsafe {
            // Inputs, stream-ordered: each sequence's next tokens = its tokens 1 .. n, then its last token.
            for (sq, &last) in pf.seqs.iter().zip(last_tokens) {
                let (dst, src) = (kv.tokens + (sq.row0 * 4) as u64, pf.tokens.device_ptr() + (sq.row0 * 4) as u64);
                if sq.n > 1 {
                    ck(sys::cuMemcpyDtoDAsync_v2(dst, src + 4, (sq.n - 1) * 4, s))?;
                }
                ck(sys::cuMemsetD32Async(dst + ((sq.n - 1) * 4) as u64, last, 1, s))?;
            }
            // e -> pf.y [m][HID], h -> pf.key [m][4][HID].
            let (e, h, xp) = (pf.y.device_ptr(), pf.key.device_ptr(), pf.x.device_ptr());
            let a = (kv.tokens, self.w("embed"), self.w("mtp.pre_fc_norm_embedding"), xp, self.w("mtp.pre_fc_norm_hidden"), EPS);
            self.stream.launch(&f(dgx_kernels::names::MTP_PRE_FC)?, &self.pf_cfg((m as u32, 1, 1), 256, 0), &mut args![a.0, a.1, a.2, a.3, a.4, a.5, e, h])?;
            // fe -> pf.value [m][HID], fh -> pf.gated [4m][HID]; X' over the target X in pf.x.
            let (fe, fh) = (pf.value.device_ptr(), pf.gated.device_ptr());
            self.pf_gemm(pf, m, "mtp.fc_embedding", e, HID, fe)?;
            self.pf_gemm(pf, dgx_shapes::HC * m, "mtp.fc_hidden", h, HID, fh)?;
            self.stream.launch(&f(dgx_kernels::names::MTP_COMBINE)?, &self.pf_cfg((m as u32, (HID / 256) as u32, 1), 256, 0), &mut args![fe, fh, xp])?;
            self.pf_hc(pf, m, "mtp.L0.hc_attn", pf.inj_attn.device_ptr(), None, false)?;
            self.pf_gemm(pf, m, "mtp.L0.qsa.in", pf.block_in.device_ptr(), HID, pf.proj.device_ptr())?;
            let p = "mtp.L0.qsa";
            let prep = f(dgx_kernels::names::QSA_PREP_KV16_IX16)?;
            let (stride, seqs, ns, cs) = (QSA_PROJ as i32, kv.seqs, 1i32, kv.cos_sin);
            let (qn, kn, iqn, ikn) = (self.w(&format!("{p}.q_norm")), self.w(&format!("{p}.k_norm")), self.w(&format!("{p}.iq_norm")), self.w(&format!("{p}.ik_norm")));
            let (ks, vs) = (1f32, 1f32);
            for sq in &pf.seqs {
                // The engine's MTP page pool (the lane's table row and ring) when it has one, else the head's own KV.
                let (kvp, ckp, ring, tbl, tw) = match self.mtp_kv_ptrs_at(sq.lane) {
                    Some((a, b, c, d, e)) => (a, b, c, d, e),
                    None => (kv.kv, kv.ck, kv.ring, kv.table, kv.pages as i32),
                };
                // One sequence per launch, its rows by pointer offset (the descriptor is
                // rewritten in stream order before each launch).
                for (i, v) in [0u32, sq.n as u32, sq.pos0 as u32, 0].into_iter().enumerate() {
                    ck(sys::cuMemsetD32Async(kv.seqs + (i * 4) as u64, v, 1, s))?;
                }
                let proj = super::ptr16(&pf.proj, sq.row0 * QSA_PROJ);
                let (qo, iqo) = (super::ptr16(&pf.q, sq.row0 * dgx_shapes::NQ * dgx_shapes::HEAD_DIM), pf.iq.device_ptr() + (sq.row0 * 4 * 128 * 2) as u64);
                self.stream.launch(
                    &prep,
                    &self.pf_cfg((1 + sq.n as u32, 1, 1), 256, 0),
                    &mut args![proj, stride, seqs, ns, tbl, tw, cs, qn, kn, iqn, ikn, ks, vs, qo, iqo, kvp, ckp, ring],
                )?;
                // The MTP key ring at each prefix-snapshot boundary the pass crossed (the
                // target rings' counterpart): raw indexer keys of the 16 rows before it.
                if self.st.mtp && sq.snaps > 0 {
                    let (base, stride) = self.snap_mtp_ring();
                    self.snap_rows(pf, sq.snaps, sq.pos0, sq.slots(pf), proj, QSA_PROJ, super::QSA_IK_OFF, 128, 16, 16, base, stride)?;
                }
            }
        }
        Ok(())
    }
}
