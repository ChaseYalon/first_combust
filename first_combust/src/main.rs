mod nn;
mod schedule;

use crate::nn::train_and_run_nn;
fn main() -> anyhow::Result<()> {
    return train_and_run_nn();
}