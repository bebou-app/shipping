//! Pulling the poly mailer by hand.
//!
//! The engine holds a hand-sized patch of film (`HAND_RADIUS`) at the hand point and measures the
//! force the film pulls on the hand with (film tension plus the weight it carries). The hand follows
//! the pointer, slower as that force nears what the film can bear, and backs off past it: the
//! rupture point.

use crate::parcel::V3;

/// Radius of the film patch a hand holds when grabbing the bag, in cm (about 8 cm across).
pub const HAND_RADIUS: f32 = 4.0;
/// Tensile strength of LDPE mailer film, in Pa (it yields around 8 to 12 MPa).
const FILM_STRENGTH: f32 = 10e6;
/// Fastest the hand moves, in cm per simulated second, and how fast it gets up to speed (cm/s²):
/// a hand does not jerk a parcel from rest to full speed.
const HAND_SPEED: f32 = 120.0;
const HAND_ACCEL: f32 = 400.0;

/// Force one hand can pull on the film with before it tears, in newtons (one sheet across the hand).
pub fn capacity_newtons(film_microns: f32) -> f32 {
    FILM_STRENGTH * (2.0 * HAND_RADIUS / 100.0) * film_microns * 1e-6
}

#[inline]
fn dist(a: V3, b: V3) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[derive(Clone, Copy, Debug)]
pub struct Hand {
    /// Where the hand holds the film.
    pub target: V3,
    /// Where the pointer wants it.
    pub want: V3,
    /// Last target where the film held.
    safe: V3,
    /// True while the pull is held back at the rupture point.
    pub torn: bool,
    /// Hand velocity, cm/s.
    vel: V3,
}

impl Hand {
    pub fn new(at: V3) -> Hand {
        Hand { target: at, want: at, safe: at, torn: false, vel: [0.0; 3] }
    }

    /// Once per frame, with the force on the hand and what the film can bear (newtons), whether the
    /// film gave way this frame, and the simulated time step.
    pub fn update(&mut self, force: f32, capacity: f32, gave_way: bool, dt: f32) {
        if gave_way || force > capacity {
            // back off toward the last point where the film held
            for i in 0..3 {
                self.target[i] += (self.safe[i] - self.target[i]) * 0.5;
            }
            self.vel = [0.0; 3];
            self.torn = true;
            return;
        }
        self.safe = self.target;
        let (t, w) = (self.target, self.want);
        let d = dist(t, w);
        // speed toward the pointer: slower as the force nears what the film bears, and slowing down
        // before arriving (v² = 2·a·d)
        let room = ((0.9 * capacity - force) / (0.5 * capacity)).clamp(0.03, 1.0);
        let speed = (HAND_SPEED * room).min((2.0 * HAND_ACCEL * d).sqrt());
        let goal = if d > 1e-6 { [0, 1, 2].map(|i| (w[i] - t[i]) / d * speed) } else { [0.0; 3] };
        let dv = [0, 1, 2].map(|i| goal[i] - self.vel[i]);
        let dvl = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
        let k = if dvl > HAND_ACCEL * dt { HAND_ACCEL * dt / dvl } else { 1.0 };
        for i in 0..3 {
            self.vel[i] += dv[i] * k;
        }
        let step = [0, 1, 2].map(|i| self.vel[i] * dt);
        let sl = (step[0] * step[0] + step[1] * step[1] + step[2] * step[2]).sqrt();
        let f = if sl > d { d / sl } else { 1.0 };
        for i in 0..3 {
            self.target[i] += step[i] * f;
        }
        self.torn = force > 0.8 * capacity && d > 0.5;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_hand_bears_a_few_kilograms_with_60_micron_film() {
        let kg = capacity_newtons(60.0) / 9.81;
        assert!(kg > 3.0 && kg < 8.0, "{kg}");
    }
}
