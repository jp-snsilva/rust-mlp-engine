use std::time::Instant;

use crate::data::{Data, DataMiniBatches};
use crate::modules::sequential::Sequential;
use crate::optim::Optimizer;
use crate::optim::grad::Grad;
use crate::optim::loss::Loss;

pub struct Trainer<O: Optimizer, L: Loss> {
    pub model: Sequential,
    pub optimizer: O,
    pub loss_fn: L,
    batch_size: usize,
    pub log_every: Option<usize>,
}

impl<O: Optimizer, L: Loss> Trainer<O, L> {
    pub fn new(model: Sequential, optimizer: O, loss_fn: L) -> Self {
        Self {
            model,
            optimizer,
            loss_fn,
            batch_size: 1024,
            log_every: None,
        }
    }

    pub fn train_epoch(&mut self, loader: &mut DataMiniBatches<'_>) -> f32 {
        let mut epoch_loss = 0.0;
        let mut total_samples = 0usize;

        for batch in loader.iter_epoch() {
            //sigma_grad = accumulator(∑)
            let mut sigma_grad = Grad::zeros(&self.model);
            for sample in &batch {
                let cache = self.model.forward_cache(&sample.input);
                let (loss, delta) = self
                    .loss_fn
                    .forward_backward(cache.output(), &sample.target);

                epoch_loss += loss;

                let sample_grad = Grad::backward_with_delta(&self.model, &cache, delta);
                sigma_grad.add_assign(&sample_grad);
            }

            sigma_grad.scale(1.0 / batch.len() as f32);
            self.optimizer.step(&mut self.model, &sigma_grad);
            total_samples += batch.len();
        }

        epoch_loss / total_samples as f32
    }

    pub fn fit(mut self, dataset: &[Data], epochs: usize, seed: u64) -> (Sequential, Vec<f32>) {
        let mut loader = DataMiniBatches::new(dataset, self.batch_size, seed);
        let mut history = Vec::with_capacity(epochs);

        let width = epochs.max(1).to_string().len();
        let start = Instant::now();
        let mut last_log = Instant::now();

        for epoch in 0..epochs {
            let loss = self.train_epoch(&mut loader);
            history.push(loss);

            if let Some(every) = self.log_every {
                if epoch == 0 || (epoch + 1) % every == 0 || epoch + 1 == epochs {
                    let elapsed = last_log.elapsed();
                    println!(
                        "Epoch [{:>width$}/{epochs}] | Loss: {:>8.6} | Time: {:>9.2?}",
                        epoch + 1,
                        loss,
                        elapsed,
                        width = width,
                    );
                    last_log = Instant::now();
                }
            }
        }

        if self.log_every.is_some() {
            println!("{:-<56}", "");
            println!("Total time: {:.2?}", start.elapsed());
        }

        (self.model, history)
    }

    pub fn batch_size(mut self, value: usize) -> Self {
        self.batch_size = value;
        self
    }

    pub fn log_every(mut self, every: usize) -> Self {
        self.log_every = Some(every.max(1));
        self
    }
}
