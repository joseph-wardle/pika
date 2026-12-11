//! `pika` checks that this machine can run the renderer. It exits with 0 only if the
//! first-frame check matched, its shifted control failed by the predicted count, the surfel lists
//! linked planes in order, and validation reported nothing. The renderer itself is the library,
//! and a host's frame starts at `pika_render` in `src/abi.rs`.

mod check;

use std::process::ExitCode;

use pika::{gpu, shader};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let instance = gpu::Instance::new()?;
    println!(
        "Vulkan loader {}",
        gpu::version_string(instance.loader_version)
    );
    match instance.validation_messages() {
        Some(_) => println!("validation: on (sync)"),
        None => println!("validation: not found"),
    }
    for (i, d) in instance.devices.iter().enumerate() {
        let status = d.unsuitable_reason().unwrap_or("ok");
        println!(
            "  [{i}] {}  {:?}  Vulkan {}  {:.1} GiB  ray query: {}  {status}",
            d.name,
            d.kind,
            gpu::version_string(d.api_version),
            d.vram_bytes as f64 / (1u64 << 30) as f64,
            if d.ray_query { "yes" } else { "no" },
        );
    }

    let index = gpu::choose(&instance.devices).ok_or(
        "no suitable Vulkan device: Pika needs a GPU with Vulkan 1.3 and a graphics+compute \
         queue with timestamps. Check the driver with `vulkaninfo --summary`.",
    )?;
    let device = instance.open(index)?;
    println!(
        "opened [{index}] {}, queue family {}",
        instance.devices[index].name, device.queue_family
    );
    let ([shader, lists, sort], _) = shader::builtins(["check", "lists", "sort"])?;
    println!(
        "slangc {}: check.slang is {} SPIR-V words",
        shader.slangc_version,
        shader.spirv.len()
    );

    let mut offscreen = check::Offscreen::new(&device, &shader)?;
    let reference = check::expected(check::RECT);
    let drawn = check::mismatches(&reference, &offscreen.draw(check::RECT)?);
    let shifted = check::mismatches(&reference, &offscreen.draw(check::SHIFTED)?);
    println!("first frame: {drawn} mismatched pixels (must be 0)");
    println!(
        "shifted control: {shifted} mismatched pixels (must be {})",
        check::SHIFTED_MISMATCHES
    );

    let listed_in_order = check::lists(&device, &lists, &sort)?;

    // Read the count after the device is destroyed, because vkDestroyDevice reports leaks.
    drop(offscreen);
    drop(device);
    match instance.validation_messages() {
        Some(0) => println!("validation: 0 messages"),
        Some(n) => return Err(format!("validation reported {n} messages (printed above)")),
        None => {}
    }
    if drawn != 0 || shifted != check::SHIFTED_MISMATCHES {
        return Err("the first-frame check failed (counts above)".into());
    }
    if !listed_in_order {
        return Err("the surfel lists check failed (counts above)".into());
    }
    Ok(())
}
