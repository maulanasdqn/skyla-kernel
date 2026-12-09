//! Prints the device and the subgroup layout that the driver gives a
//! `[subgroup, 4, 1]` workgroup.

fn main() -> anyhow::Result<()> {
    let ctx = skyla_vk::Context::new()?;
    println!(
        "{} | subgroup size control: {}",
        ctx.device_name(),
        ctx.subgroup_size_control()
    );
    let threads = ctx.subgroup_size as usize * 4;
    let mut out = ctx.alloc_host(16 * threads as u64)?;
    let p = ctx.create_pipeline("probe", &[])?;
    p.bind_buffers(&[&out]);
    let rec = ctx.record(false, |r| {
        r.dispatch(&p, [1, 1, 1], &[]);
        r.host_barrier();
    })?;
    ctx.replay(&rec)?;
    let words = out.as_u32_mut().expect("mapped");
    for i in (0..threads).step_by(ctx.subgroup_size as usize / 2) {
        let w = &words[4 * i..4 * i + 4];
        println!(
            "invocation {i:>4}: size {} subgroups {} id {} lane {}",
            w[0], w[1], w[2], w[3]
        );
    }
    Ok(())
}
