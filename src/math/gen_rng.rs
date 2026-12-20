use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[derive(Clone, Copy, Debug)]
pub enum WeightsInit {
    Uniform,
    Xavier,
    Zeros,
}

impl WeightsInit {
    pub fn generate(
        &self,
        in_size: usize,
        out_size: usize,
        seed: u64,
        stream_offset: u128,
    ) -> Vec<f32> {
        let total = in_size * out_size;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        rng.set_stream(stream_offset as u64);

        let limit = (6.0 / (in_size + out_size) as f32).sqrt();

        match self {
            WeightsInit::Uniform => (0..total).map(|_| rng.random_range(-1.0..1.0)).collect(),
            WeightsInit::Xavier => (0..total)
                .map(|_| rng.random_range(-limit..limit))
                .collect(),
            WeightsInit::Zeros => vec![0.0; in_size * out_size],
        }
    }
}
