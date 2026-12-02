//! The probe grid over the static scene.

use std::collections::{BTreeMap, HashMap};

use crate::draw;
use crate::link::Links;
use crate::store::{Instancer, Instancing, Store};

/// At 32 bytes each, 2 MB.
const PROBES: u64 = 1 << 16;

/// Cubic cells, with a probe at each centre.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Grid {
    /// The corner of the first cell.
    pub origin: [f32; 3],
    pub cell: f32,
    pub cells: [u32; 3],
}

/// Fits the most cells that `PROBES` allows over the 1st to 99th percentile of the points on each
/// axis, so a lone mesh far off, such as a backdrop kilometres wide, falls outside and reads as
/// sky. `None` when the points span nothing.
pub fn place(points: &[[f32; 3]]) -> Option<Grid> {
    let last = points.len().checked_sub(1)?;
    let mut lo = [0.0; 3];
    let mut hi = [0.0; 3];
    for axis in 0..3 {
        let mut values: Vec<f32> = points.iter().map(|p| p[axis]).collect();
        lo[axis] = *values.select_nth_unstable_by(last / 100, f32::total_cmp).1;
        hi[axis] = *values
            .select_nth_unstable_by(last - last / 100, f32::total_cmp)
            .1;
    }
    let extent: [f32; 3] = std::array::from_fn(|a| hi[a] - lo[a]);
    let longest = extent.into_iter().fold(0.0, f32::max);
    if longest.is_nan() || longest <= 0.0 {
        return None;
    }
    let cells = |cell: f32| extent.map(|e| ((e / cell).ceil() as u32).max(1));
    let fits = |cell| cells(cell).iter().map(|&n| u64::from(n)).product::<u64>() <= PROBES;
    // The smallest cell that fits, between one that may not and one that does.
    let (mut small, mut large) = (longest / PROBES as f32, longest);
    for _ in 0..32 {
        let mid = (small + large) / 2.0;
        if fits(mid) {
            large = mid;
        } else {
            small = mid;
        }
    }
    let cells = cells(large);
    let origin = std::array::from_fn(|a| (lo[a] + hi[a] - cells[a] as f32 * large) / 2.0);
    Some(Grid {
        origin,
        cell: large,
        cells,
    })
}

/// The meshes the bake sees, with their placements: each mesh that has not moved, under no
/// instancer that has.
pub fn statics(store: &Store, tags: &[String]) -> BTreeMap<u64, Vec<[f64; 16]>> {
    let instancers = draw::by_path(store);
    let links = Links::new(store);
    let mut statics = BTreeMap::new();
    for (&id, mesh) in store.meshes() {
        if mesh.moving {
            continue;
        }
        // Drawing warns of a broken instancer.
        let Ok(placements) = draw::placements(&instancers, &links, mesh, tags) else {
            continue;
        };
        if carried(
            &instancers,
            mesh.instancing.as_ref().and_then(Option::as_ref),
        ) {
            continue;
        }
        statics.insert(id, placements.into_iter().map(|(m, _)| m).collect());
    }
    statics
}

/// The world points of `statics`.
pub fn points(store: &Store, statics: &BTreeMap<u64, Vec<[f64; 16]>>) -> Vec<[f32; 3]> {
    let mut world = Vec::new();
    for (id, placements) in statics {
        let Some(points) = &store.meshes()[id].points else {
            continue;
        };
        for m in placements {
            // Row vectors, with the translation in the last row.
            let moved = |p: &[f32; 3]| {
                std::array::from_fn(|j| {
                    let dot = (0..3).map(|i| f64::from(p[i]) * m[i * 4 + j]).sum::<f64>();
                    (dot + m[12 + j]) as f32
                })
            };
            world.extend(points.iter().map(moved));
        }
    }
    world
}

/// Whether an instancer above has moved. Placement has refused a chain that loops.
fn carried<'a>(instancers: &HashMap<&str, &'a Instancer>, mut at: Option<&'a Instancing>) -> bool {
    while let Some(instancing) = at {
        let Some(instancer) = instancers.get(instancing.instancer.as_str()) else {
            return false;
        };
        if instancer.moving {
            return true;
        }
        at = instancer.parent.as_ref().and_then(Option::as_ref);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{InstanceCategories, InstancePrimvars};

    /// A room of points, 10 units a side, with `far` points split between two corners 1 km out.
    fn room(far: usize) -> Vec<[f32; 3]> {
        let side = 20;
        let mut points: Vec<[f32; 3]> = (0..side * side * side)
            .map(|i| [i % side, i / side % side, i / side / side].map(|v| v as f32 / 2.0 + 0.25))
            .collect();
        points.extend((0..far).map(|i| [if i % 2 == 0 { -1e5 } else { 1e5 }; 3]));
        points
    }

    #[test]
    fn a_lone_far_mesh_falls_outside_the_grid() {
        // 40 far points are 0.25% each side, below the percentile.
        let grid = place(&room(40)).unwrap();
        assert_eq!(grid.cells, [40; 3]);
        assert!((grid.cell * 40.0 - 9.5).abs() < 1e-3, "{grid:?}");
        assert!((grid.origin[0] - 0.25).abs() < 1e-3, "{grid:?}");
        // Control: at 2.5% each side, the far points are inside the percentile and the box.
        let grid = place(&room(400)).unwrap();
        assert!(grid.cell * 40.0 > 1e5, "{grid:?}");
    }

    fn shifted(x: f64) -> [f64; 16] {
        let mut m = [0.0; 16];
        for i in [0, 5, 10, 15] {
            m[i] = 1.0;
        }
        m[12] = x;
        m
    }

    #[test]
    fn only_meshes_that_never_moved_give_points() {
        let mut store = Store::new();
        let i = store.insert_instancer("/i".into());
        store.set_instancer_parent(i, None).unwrap();
        store.set_instancer_transform(i, shifted(0.0)).unwrap();
        let spread = |y| InstancePrimvars {
            translations: Some(vec![[0.0; 3], [0.0, y, 0.0]]),
            ..InstancePrimvars::default()
        };
        store.set_instance_primvars(i, spread(100.0)).unwrap();
        let categories = InstanceCategories::default();
        store.set_instance_categories(i, categories).unwrap();
        let mut mesh = |path: &str, instancing| {
            let id = store.insert_mesh(path.into());
            store.set_points(id, vec![[1.0, 2.0, 3.0]]).unwrap();
            store.set_transform(id, shifted(10.0)).unwrap();
            store.set_visible(id, true).unwrap();
            store.set_instancing(id, instancing).unwrap();
            id
        };
        let lone = mesh("/lone", None);
        let instancing = Instancing {
            instancer: "/i".into(),
            indices: vec![0, 1],
        };
        mesh("/instanced", Some(instancing));
        let mut world = points(&store, &statics(&store, &[]));
        world.sort_by(|a, b| a[1].total_cmp(&b[1]));
        let expected = [[11.0, 2.0, 3.0], [11.0, 2.0, 3.0], [11.0, 102.0, 3.0]];
        assert_eq!(world, expected);

        // Control: once each has moved, neither gives any.
        store.set_transform(lone, shifted(20.0)).unwrap();
        store.set_instance_primvars(i, spread(200.0)).unwrap();
        assert!(points(&store, &statics(&store, &[])).is_empty());
    }

    #[test]
    fn a_flat_scene_spends_its_probes_in_two_axes() {
        let floor: Vec<[f32; 3]> = room(0).into_iter().map(|[x, y, _]| [x, y, 0.0]).collect();
        assert_eq!(place(&floor).unwrap().cells, [256, 256, 1]);
        // Control: a single point spans nothing.
        assert_eq!(place(&[[1.0; 3]; 8]), None);
    }
}
