//! Lower the validated Vietnamese Zapformer to ordered Metal dispatches.
//! Scratch sizes are floats per padded input row, shared across all layers.
use super::*;
pub type Backend = Box<dyn Fn(&mut [f32], usize, usize) -> bool + Send + Sync>;
pub const MAX_ROWS: usize = 1536;

pub enum Buffer<'a> {
    Temp(usize),
    Codes(&'a [u8]),
    Values(&'a [f32]),
    /// Codes and scales in one buffer.
    #[cfg(windows)]
    Int4(crate::Grouped<'a>),
    Relative(Vec<f32>),
}

pub enum Grid {
    Elements(usize),
    Groups(usize, usize),
    Matmul,
    Channels(usize),
}

pub struct Step {
    pub name: &'static str,
    pub buffers: Vec<usize>,
    pub ds: usize,
    pub grid: Grid,
    pub dims: [u32; 4],
    pub factors: [f32; 4],
}
pub struct Graph<'a> {
    pub buffers: Vec<Buffer<'a>>,
    pub steps: Vec<Step>,
    ds: usize,
}

const X: usize = 0;
const SRC: usize = 1;
const BYPASS: usize = 2;
const MID: usize = 3;
const NORM: usize = 4;
const QKP: usize = 5;
const VG: usize = 6;
const V: usize = 7;
const MEAN: usize = 8;
const HEAD: usize = 9;
const HIDDEN: usize = 10;
const XY: usize = 11;
const SUM: usize = 12;
const DELTA: usize = 13;

impl<'a> Graph<'a> {
    fn add(&mut self, b: Buffer<'a>) -> usize {
        self.buffers.push(b);
        self.buffers.len() - 1
    }
    fn op(
        &mut self,
        name: &'static str,
        grid: Grid,
        buffers: &[usize],
        d: usize,
        factors: [f32; 4],
    ) {
        self.steps.push(Step {
            name,
            grid,
            buffers: buffers.to_vec(),
            ds: self.ds,
            dims: [d as u32, 0, 0, 0],
            factors,
        });
    }
    // flags: add residual, SiLU, scale the input by 3 (causal conv).
    fn linear(
        &mut self,
        l: &'a Linear,
        input: usize,
        output: usize,
        k: usize,
        n: usize,
        residual: Option<usize>,
        silu: bool,
        triple: bool,
    ) -> R<()> {
        #[cfg(windows)]
        let int4 = l.w.grouped(n, k, true).map(|w| self.add(Buffer::Int4(w)));
        #[cfg(not(windows))]
        let int4 = None;
        let (dense, weights, values) = if let Some(both) = int4 {
            (false, both, both)
        } else {
            let (codes, data) =
                l.w.gpu_panels(n, k)
                    .ok_or("Unsupported Zapformer matrix layout")?;
            let values = self.add(Buffer::Values(data));
            if codes.is_empty() {
                (true, values, values)
            } else {
                (false, self.add(Buffer::Codes(codes)), values)
            }
        };
        let bias = match &l.b {
            None => values,
            Some(b) if b.len() == n => self.add(Buffer::Values(b)),
            _ => return Err(SHAPE),
        };
        let flags = residual.is_some() as u32
            | (silu as u32) << 1
            | (triple as u32) << 2
            | (l.b.is_some() as u32) << 3;
        self.steps.push(Step {
            name: if dense {
                "zap_dense"
            } else {
                "zap_int4"
            },
            buffers: vec![
                input,
                weights,
                values,
                bias,
                residual.unwrap_or(input),
                output,
            ],
            ds: self.ds,
            grid: Grid::Matmul,
            dims: [n as u32, k as u32, flags, 0],
            factors: [0.; 4],
        });
        Ok(())
    }
    fn ff(&mut self, ff: &'a ZapFfn, d: usize, input: usize, output: usize) -> R<()> {
        let hidden = ff.in_proj.n();
        if !matches!(hidden, 1024 | 1536) {
            return Err(SHAPE);
        }
        self.linear(&ff.in_proj, input, HIDDEN, d, hidden, None, true, false)?;
        self.linear(
            &ff.out_proj,
            HIDDEN,
            output,
            hidden,
            d,
            Some(input),
            false,
            false,
        )
    }
    fn rms(&mut self, norm: &RmsNorm, input: usize, output: usize, d: usize) {
        self.op(
            "zap_rms",
            Grid::Groups(1, 32),
            &[input, output],
            d,
            [norm.scale, norm.eps2, 0., 0.],
        );
    }
}

pub(crate) fn build(z: &ZapEncoder) -> R<Graph<'_>> {
    if z.d0 != 256 || z.enc_dim != 512 || z.ds_max != 4 || z.stacks.len() != 4 {
        return Err(SHAPE);
    }
    let mut g = Graph {
        buffers: [
            256, 512, 512, 512, 512, 400, 768, 256, 512, 256, 1536, 1024, 1, 256,
        ]
        .into_iter()
        .map(Buffer::Temp)
        .collect(),
        steps: vec![],
        ds: 1,
    };
    // The position table depends only on the signed offset, not the audio.
    let basis = relative_basis(MAX_ROWS);
    for (st, (ds, d, nl)) in
        z.stacks
            .iter()
            .zip([(1, 256, 3), (2, 384, 4), (4, 512, 12), (2, 384, 4)])
    {
        if (st.ds, st.dim, st.layers.len()) != (ds, d, nl) {
            return Err(SHAPE);
        }
        g.ds = ds;
        g.linear(&st.proj, X, SRC, 256 * ds, d, None, false, false)?;
        g.op(
            "zap_init",
            Grid::Elements(d),
            &[SRC, BYPASS],
            d,
            [st.input_scale, st.residual_scales[0], 0., 0.],
        );
        for (i, l) in st.layers.iter().enumerate() {
            g.ff(&l.ff1, d, SRC, MID)?;
            let a = &l.attn;
            if (a.heads, a.qd, a.pd, a.vd) != (4, 48, 4, 64) {
                return Err(SHAPE);
            }
            g.rms(&a.in_norm, SRC, NORM, d);
            g.linear(&a.qkp_in_proj, NORM, QKP, d, 400, None, false, false)?;
            g.linear(&a.vg_in_proj, MID, VG, d, 768, None, false, false)?;
            let wm = g.add(Buffer::Values(&a.wm_w));
            g.op(
                "zap_gates",
                Grid::Channels(256),
                &[VG, wm, V, MEAN],
                256,
                [0.; 4],
            );
            let rel = g.add(Buffer::Relative(gemm(&a.rel_w, 16, &basis, None)));
            g.op(
                "zap_attention",
                Grid::Groups(4, 128),
                &[QKP, V, MEAN, VG, rel, HEAD],
                MAX_ROWS,
                [0.; 4],
            );
            g.linear(&a.out_proj, HEAD, MID, 256, d, Some(MID), false, false)?;
            if let Some(c) = &l.conv {
                if c.kernel != 31 || c.dim != d {
                    return Err(SHAPE);
                }
                g.linear(&c.in_proj, MID, XY, d, d * 2, None, false, true)?;
                let wm = g.add(Buffer::Values(&c.wm_w));
                let dw = g.add(Buffer::Values(&c.dw_w));
                g.op("zap_mean", Grid::Channels(d), &[XY, wm, MEAN], d, [0.; 4]);
                g.op(
                    "zap_depth",
                    Grid::Elements(d),
                    &[XY, MEAN, dw, NORM],
                    d,
                    [0.; 4],
                );
                g.linear(&c.out_proj, NORM, MID, d, d, Some(MID), false, false)?;
                g.ff(l.ff2.as_ref().ok_or(SHAPE)?, d, MID, NORM)?;
            }
            let end = if l.conv.is_some() { NORM } else { MID };
            g.op("zap_mix", Grid::Groups(1, 32), &[SRC, end, SUM], d, [0.; 4]);
            let norm = &l.norm;
            g.op(
                "zap_seq",
                Grid::Groups(1, 32),
                &[SRC, SUM, BYPASS],
                d,
                [
                    norm.scale,
                    norm.offset,
                    norm.ballast_frames,
                    norm.ballast_sum,
                ],
            );
            g.steps.last_mut().unwrap().dims[3] = st.residual_scales[i + 1].to_bits();
        }
        g.linear(
            &st.proj_t,
            BYPASS,
            DELTA,
            d,
            256 * ds,
            Some(X),
            false,
            false,
        )?;
        g.op(
            "zap_copy",
            Grid::Elements(256 * ds),
            &[DELTA, X],
            256 * ds,
            [0.; 4],
        );
    }
    g.ds = 2;
    g.rms(&z.out_norm, X, X, 512);
    Ok(g)
}
