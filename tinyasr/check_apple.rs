#[test]
fn matches_silero_filters() {
    let data = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../models/silero_vad.onnx"
    ))
    .unwrap();
    let mut vad = Vad::from_onnx(&data).unwrap();
    let window = vad.fft_window.take().expect("The pinned VAD must use vDSP");
    let mut x = [0.; 640];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (i as f32 * 0.73).sin() + (i % 11) as f32 * 0.02;
    }
    let reference = vad.spectrum(&x);
    let fast = crate::fbank::apple::vad_spectrum(&x, &window).unwrap();
    assert_eq!(reference.len(), fast.len());
    for (&a, &b) in reference.iter().zip(&fast) {
        assert!((a - b).abs() < 1e-4, "vDSP {b}, Silero {a}");
    }
}
