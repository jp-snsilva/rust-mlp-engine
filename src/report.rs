use crate::modules::{AnyModule, Sequential};
use std::time::Duration;

pub struct ModelStats {
    pub weights: usize,
    pub biases: usize,
    pub linear_layers: usize,
}

impl ModelStats {
    pub fn from_model(module: &Sequential) -> Self {
        let mut weights = 0;
        let mut biases = 0;
        let mut linear_layers = 0;

        for each_module in &module.modules {
            if let AnyModule::Linear(layer) = each_module {
                weights += layer.weights.len();
                biases += layer.bias.len();
                linear_layers += 1;
            }
        }

        Self {
            weights,
            biases,
            linear_layers,
        }
    }

    pub fn total_parameters(&self) -> usize {
        self.weights + self.biases
    }

    pub fn footprint_kb_f32(&self) -> f32 {
        (self.total_parameters() * std::mem::size_of::<f32>()) as f32 / 1024.0
    }
}

pub struct EvaluationReport {
    pub title: String,
    pub epochs: usize,
    pub duration: Duration,
    pub samples_per_sec: f64,
    pub final_loss: f32,
    pub stats: ModelStats,
}

impl EvaluationReport {
    pub fn new(
        title: impl Into<String>,
        stats: ModelStats,
        epochs: usize,
        dataset_len: usize,
        duration: Duration,
        final_loss: f32,
    ) -> Self {
        let total_samples = (epochs * dataset_len) as f64;
        let samples_per_sec = total_samples / duration.as_secs_f64();

        Self {
            title: title.into(),
            epochs,
            duration,
            samples_per_sec,
            final_loss,
            stats,
        }
    }

    pub fn print(&self) {
        let w = 52;
        let ms = self.duration.as_secs_f64() * 1000.0;
        let total_params = self.stats.total_parameters();
        let footprint = self.stats.footprint_kb_f32();

        println!("┌{:─<w$}┐", "");
        println!("│ {:<width$} │", self.title, width = w - 2);
        println!("├{:─<w$}┤", "");
        println!("│ {:<16} {:>33} │", "Precision", "f32");
        println!("│ {:<16} {:>33} │", "Epochs", self.epochs);
        println!("│ {:<16} {:>30.2} ms │", "Elapsed", ms);
        println!(
            "│ {:<16} {:>23.0} samples/s │",
            "Throughput", self.samples_per_sec
        );
        println!("│ {:<16} {:>33.6} │", "Final loss", self.final_loss);
        println!("├{:─<w$}┤", "");
        println!(
            "│ {:<16} {:>33} │",
            "Linear layers", self.stats.linear_layers
        );
        println!(
            "│ {:<16} {:>33} │",
            "Params (W + B)",
            format!(
                "{} ({}w + {}b)",
                total_params, self.stats.weights, self.stats.biases
            )
        );
        println!("│ {:<16} {:>30.2} KB │", "Memory footprint", footprint);
        println!("└{:─<w$}┘", "");
    }
}
