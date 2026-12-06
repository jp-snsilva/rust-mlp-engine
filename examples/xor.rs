
use rust_mlp_engine::neuralnetwork::Network;


fn main(){

    let mut net = Network::new(&[2, 8, 8, 1]);

    let dataset: [(&[f32], &[f32]); 4] = [
        (&[0.0, 0.0], &[0.0]),
        (&[1.0, 0.0], &[1.0]),
        (&[0.0, 1.0], &[1.0]),
        (&[1.0, 1.0], &[0.0]),
    ];

    let rate = 0.5;
    let epochs = 15_000;

    for _ in 0..epochs{
        net.train_batch(&dataset, rate);
    }

    println!("=== RESULTADO DA PORTA XOR ===");
    for &(inputs, targets) in &dataset {
        let pred = net.predict(inputs)[0];
        let class = if pred > 0.85 { 1 } else { 0 };
        println!(
            "In: ({}, {}) | Esperado: {} | Pred: {:.4} -> {}",inputs[0], inputs[1], targets[0], pred, class);
    }
}
