use crate::math::gen_rng::WeightsInit;
use crate::modules::activations::Activations;
use crate::modules::linear::Linear;
use crate::modules::{AnyModule, Module};
use crate::report::{EvaluationReport, ModelStats};
use std::time::Duration;

pub struct Sequential {
    pub modules: Vec<AnyModule>,
    pub current_dim: usize,
    pub seed: u64,
    pub stream_offset: u128,
    pub default_init: WeightsInit,
}

impl Sequential {
    pub fn new(in_dim: usize, seed: u64) -> Self {
        Self {
            modules: Vec::new(),
            current_dim: in_dim,
            seed,
            stream_offset: 0,
            default_init: WeightsInit::Xavier,
        }
    }

    pub fn with_init(mut self, init: WeightsInit) -> Self {
        self.default_init = init;
        self
    }

    pub fn linear(self, out_dim: usize) -> Self {
        let init = self.default_init;
        self.linear_with(out_dim, init)
    }

    pub fn linear_with(mut self, out_dim: usize, init: WeightsInit) -> Self {
        let layer = Linear::from_init(
            self.current_dim,
            out_dim,
            init,
            self.seed,
            self.stream_offset,
        );
        self.modules.push(AnyModule::Linear(layer));
        self.current_dim = out_dim;
        self.stream_offset += 1;
        self
    }

    pub fn relu(mut self) -> Self {
        self.modules.push(AnyModule::Activation(Activations::Relu));
        self
    }

    pub fn sigmoid(mut self) -> Self {
        self.modules
            .push(AnyModule::Activation(Activations::Sigmoid));
        self
    }

    pub fn forward_cache(&self, inputs: &[f32]) -> ForwardCache {
        let mut cache = ForwardCache::with_capacity(self.modules.len() + 1);
        cache.trace.push(inputs.to_vec());

        for module in &self.modules {
            let pred = cache.trace.last().unwrap();
            let out = module.forward(pred);
            cache.trace.push(out);
        }

        cache
    }

    pub fn stats(&self) -> ModelStats {
        ModelStats::from_model(self)
    }

    pub fn report(
        &self,
        title: &str,
        epochs: usize,
        dataset_len: usize,
        duration: Duration,
        final_loss: f32,
    ) -> EvaluationReport {
        EvaluationReport::new(
            title,
            self.stats(),
            epochs,
            dataset_len,
            duration,
            final_loss,
        )
    }
}

pub struct ForwardCache {
    trace: Vec<Vec<f32>>,
}

impl ForwardCache {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            trace: Vec::with_capacity(capacity),
        }
    }

    pub fn input(&self) -> &[f32] {
        &self.trace[0]
    }

    pub fn output(&self) -> &[f32] {
        self.trace.last().expect("ForwardCache is empty")
    }

    pub fn module_input(&self, i: usize) -> &[f32] {
        &self.trace[i]
    }

    pub fn module_output(&self, i: usize) -> &[f32] {
        &self.trace[i + 1]
    }

    pub fn len(&self) -> usize {
        self.trace.len()
    }

    pub fn is_empty(&self) -> bool {
        self.trace.is_empty()
    }
}

impl Module for Sequential {
    fn forward(&self, inputs: &[f32]) -> Vec<f32> {
        let mut current = inputs.to_vec();
        for module in &self.modules {
            current = module.forward(&current);
        }

        current
    }
}
