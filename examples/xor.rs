use rust_mlp_engine::*;
use std::time::Instant;

fn main() {
    let dataset = vec![
        Data::new(&[0.0, 0.0], &[0.0]),
        Data::new(&[0.0, 1.0], &[1.0]),
        Data::new(&[1.0, 0.0], &[1.0]),
        Data::new(&[1.0, 1.0], &[0.0]),
    ];

    let model = Sequential::new(2, 29)
        .linear_with(2, WeightsInit::Xavier)
        .sigmoid()
        .linear(1)
        .sigmoid();

    let epochs = 10_000;
    let optimizer = BGD::new(1.0);

    let start = Instant::now();
    let (model, history) = Trainer::new(model, optimizer, MSE)
        .batch_size(4)
        .log_every(epochs / 20)
        .fit(&dataset, epochs, 29);
    let elapsed = start.elapsed();
    let final_loss = *history.last().unwrap();

    println!();
    model
        .report(
            "RUST-MLP-ENGINE EVALUATION REPORT",
            epochs,
            dataset.len(),
            elapsed,
            final_loss,
        )
        .print();

    for sample in &dataset {
        let pred = model.forward(&sample.input);
        println!(
            "[{:.0}, {:.0}] -> target={:.1} | pred={:.4}",
            sample.input[0], sample.input[1], sample.target[0], pred[0]
        );
    }
}
