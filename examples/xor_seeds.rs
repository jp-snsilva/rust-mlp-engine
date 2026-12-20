use rust_mlp_engine::*;
use std::time::Instant;

fn run_experiment(
    name: &str,
    hidden: usize,
    use_adam: bool,
    lr: f32,
    num_seeds: u64,
    epochs: usize,
) {
    let dataset = vec![
        Data::new(&[0.0, 0.0], &[0.0]),
        Data::new(&[0.0, 1.0], &[1.0]),
        Data::new(&[1.0, 0.0], &[1.0]),
        Data::new(&[1.0, 1.0], &[0.0]),
    ];

    let threshold = 0.01;
    let mut converged = 0usize;
    let mut stuck_local = 0usize;
    let mut loss_sum = 0.0f32;
    let mut total_ms = 0.0f64;

    for seed in 0..num_seeds {
        let model = Sequential::new(2, seed)
            .linear_with(hidden, WeightsInit::Xavier)
            .sigmoid()
            .linear(1)
            .sigmoid();

        let start = Instant::now();
        let final_loss = if use_adam {
            let optimizer = Adam::new(&model, lr);
            let (_, history) = Trainer::new(model, optimizer, MSE)
                .batch_size(4)
                .fit(&dataset, epochs, seed);
            *history.last().unwrap()
        } else {
            let optimizer = BGD::new(lr);
            let (_, history) = Trainer::new(model, optimizer, MSE)
                .batch_size(4)
                .fit(&dataset, epochs, seed);
            *history.last().unwrap()
        };
        total_ms += start.elapsed().as_secs_f64() * 1000.0;

        loss_sum += final_loss;
        if final_loss < threshold {
            converged += 1;
        } else if (final_loss - 0.125).abs() < 0.01 {
            stuck_local += 1;
        }
    }

    let rate = (converged as f32 / num_seeds as f32) * 100.0;
    let avg_loss = loss_sum / num_seeds as f32;
    let avg_ms = total_ms / num_seeds as f64;

    println!(
        "{:<20} | Conv: {:>3}/{} ({:>5.1}%) | 0.125: {:>3} | Avg Loss: {:.6} | Avg Time: {:.2}ms",
        name, converged, num_seeds, rate, stuck_local, avg_loss, avg_ms
    );
}

fn main() {
    let num_seeds = 100;
    let epochs = 10_000;

    println!(
        "XOR Benchmark ({} seeds, {} epochs, threshold < 0.01)",
        num_seeds, epochs
    );
    println!("{}", "-".repeat(92));

    run_experiment("BGD 2-2-1 (lr=1.0)", 2, false, 1.0, num_seeds, epochs);
    run_experiment("Adam 2-2-1 (lr=0.05)", 2, true, 0.05, num_seeds, epochs);
    run_experiment("Adam 2-2-1 (lr=0.01)", 2, true, 0.01, num_seeds, epochs);
    run_experiment("BGD 2-4-1 (lr=1.0)", 4, false, 1.0, num_seeds, epochs);
    run_experiment("Adam 2-4-1 (lr=0.05)", 4, true, 0.05, num_seeds, epochs);
}
