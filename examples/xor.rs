
use rust_mlp_engine::neuralnetwork::Network;


fn main(){

    let mut net = Network::new(&[2, 8, 8, 1]);

    let dataset: [(&[f32], &[f32]); 4] = [
        (&[0.0, 0.0], &[0.0]),
        (&[1.0, 0.0], &[1.0]),
        (&[0.0, 1.0], &[1.0]),
        (&[1.0, 1.0], &[0.0]),
    ];

    let rate = 0.01;
    let epochs = 5_000;

    for _ in 0..epochs{
        net.train_batch_adam(&dataset, rate);
    }

    println!("=== XOR GATE RESULT ===");
    for &(inputs, targets) in &dataset {
        let pred = net.predict(inputs)[0];
        let class = if pred > 0.85 { 1 } else { 0 };
        println!(
            "In: ({}, {}) | Expected: {} | Pred: {:.4} -> {}",inputs[0], inputs[1], targets[0], pred, class);
    }
}
