use crate::modules::Module;
use crate::math::gen_rng::WeightsInit;

pub struct Linear{
    pub in_size: usize,
    pub out_size: usize,
    pub init: WeightsInit,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Linear{
    pub fn new (in_size: usize, out_size: usize, init: WeightsInit, weights: Vec<f32>, bias: Vec<f32>) -> Self{
        assert_eq!(weights.len(), in_size * out_size, "weights len mismatch");
        assert_eq!(bias.len(), out_size, "bias len mismatch");

        Self{
            in_size,
            out_size,
            init,
            weights,
            bias,
        }
    }

    // creating a preallocate buffer
    pub fn zeros(in_size: usize, out_size:usize, init: WeightsInit) -> Self{
        let weights = vec![0.0; in_size * out_size];
        let bias = vec![0.0; out_size];

        Self{
            in_size,
            out_size,
            init,
            weights,
            bias,
        }
    }

    pub fn from_init(in_size: usize, out_size: usize, init: WeightsInit, seed: u64, offset: u128) -> Self{
        let weights = init.generate(in_size, out_size, seed, offset);
        let bias = vec![0.0; out_size];

        Self::new(in_size, out_size, init, weights, bias)
    }

}

impl Module for Linear{
    fn forward(&self, inputs: &[f32]) -> Vec<f32>{
        assert_eq!(inputs.len(), self.in_size, "input size mismatch");

        let mut outputs = Vec::with_capacity(self.out_size);

        for (row, &b) in self.weights.chunks_exact(self.in_size).zip(&self.bias){
            let dot_p: f32 = row.iter().zip(inputs.iter()).map(|(&w, &x)| w * x).sum();

            outputs.push(dot_p + b);
        }

        outputs
    }
}
