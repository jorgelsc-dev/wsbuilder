//! Deteccion de perdidas y control de congestion (RFC 9002).
//!
//! Un ACK no es la entrega: el emisor tiene que notar lo que nunca llego y
//! reenviarlo, y frenar cuando el camino lo pide. Tres detalles:
//!
//! * Solo los paquetes que piden acuse arman el temporizador.
//! * Los espacios de numeros son independientes.
//! * Un paquete se pierde por orden (tres posteriores reconocidos) o por tiempo.

use std::collections::BTreeMap;

use super::frames::{AckFrame, Frame};
use super::Level;
use crate::json::Json;

pub const PACKET_THRESHOLD: u64 = 3;
pub const TIME_THRESHOLD: f64 = 9.0 / 8.0;
pub const GRANULARITY: f64 = 0.001;
pub const INITIAL_RTT: f64 = 0.333;
pub const MAX_DATAGRAM_SIZE: usize = 1200;
pub const INITIAL_WINDOW: usize = {
    let a = 10 * MAX_DATAGRAM_SIZE;
    let b = if 14720 > 2 * MAX_DATAGRAM_SIZE {
        14720
    } else {
        2 * MAX_DATAGRAM_SIZE
    };
    if a < b {
        a
    } else {
        b
    }
};
pub const MINIMUM_WINDOW: usize = 2 * MAX_DATAGRAM_SIZE;
pub const LOSS_REDUCTION_FACTOR: f64 = 0.5;
pub const PERSISTENT_CONGESTION_THRESHOLD: u32 = 3;

/// Un paquete enviado, guardado hasta que se reconoce o se da por perdido.
#[derive(Debug, Clone)]
pub struct SentPacket {
    pub packet_number: u64,
    pub time_sent: f64,
    pub ack_eliciting: bool,
    pub in_flight: bool,
    pub size: usize,
    pub frames: Vec<Frame>,
    pub level: Level,
}

fn ms(seconds: f64) -> f64 {
    (seconds * 1_000_000.0).round() / 1000.0
}

/// RTT suavizado y su variacion (RFC 9002 seccion 5).
#[derive(Debug, Clone)]
pub struct RttEstimator {
    pub latest_rtt: f64,
    pub min_rtt: f64,
    pub smoothed_rtt: f64,
    pub rttvar: f64,
    pub samples: u64,
}

impl Default for RttEstimator {
    fn default() -> Self {
        RttEstimator {
            latest_rtt: 0.0,
            min_rtt: 0.0,
            smoothed_rtt: INITIAL_RTT,
            rttvar: INITIAL_RTT / 2.0,
            samples: 0,
        }
    }
}

impl RttEstimator {
    pub fn update(&mut self, latest_rtt: f64, ack_delay: f64, max_ack_delay: f64) {
        if latest_rtt <= 0.0 {
            return;
        }
        self.latest_rtt = latest_rtt;
        if self.samples == 0 {
            self.min_rtt = latest_rtt;
            self.smoothed_rtt = latest_rtt;
            self.rttvar = latest_rtt / 2.0;
            self.samples = 1;
            return;
        }
        self.min_rtt = self.min_rtt.min(latest_rtt);
        let delay = ack_delay.min(max_ack_delay);
        let adjusted = if latest_rtt >= self.min_rtt + delay {
            latest_rtt - delay
        } else {
            latest_rtt
        };
        self.rttvar = 0.75 * self.rttvar + 0.25 * (self.smoothed_rtt - adjusted).abs();
        self.smoothed_rtt = 0.875 * self.smoothed_rtt + 0.125 * adjusted;
        self.samples += 1;
    }

    /// Cuanto esperar antes de que el tiempo solo cuente como perdida.
    pub fn loss_delay(&self) -> f64 {
        if self.samples == 0 {
            return (TIME_THRESHOLD * INITIAL_RTT).max(GRANULARITY);
        }
        (TIME_THRESHOLD * self.smoothed_rtt.max(self.latest_rtt)).max(GRANULARITY)
    }

    /// Probe timeout.
    pub fn pto(&self, max_ack_delay: f64) -> f64 {
        self.smoothed_rtt + (4.0 * self.rttvar).max(GRANULARITY) + max_ack_delay
    }

    pub fn describe(&self) -> Json {
        crate::obj! {
            "latest_rtt_ms" => ms(self.latest_rtt),
            "smoothed_rtt_ms" => ms(self.smoothed_rtt),
            "rttvar_ms" => ms(self.rttvar),
            "min_rtt_ms" => ms(self.min_rtt),
            "samples" => self.samples,
        }
    }
}

/// NewReno, el algoritmo por defecto de RFC 9002 seccion 7.
#[derive(Debug, Clone)]
pub struct CongestionControl {
    pub max_datagram_size: usize,
    pub congestion_window: usize,
    pub bytes_in_flight: usize,
    pub ssthresh: Option<usize>,
    pub recovery_start_time: f64,
    pub congestion_events: u64,
}

impl Default for CongestionControl {
    fn default() -> Self {
        CongestionControl {
            max_datagram_size: MAX_DATAGRAM_SIZE,
            congestion_window: INITIAL_WINDOW,
            bytes_in_flight: 0,
            ssthresh: None,
            recovery_start_time: 0.0,
            congestion_events: 0,
        }
    }
}

impl CongestionControl {
    pub fn in_slow_start(&self) -> bool {
        self.ssthresh.map_or(true, |s| self.congestion_window < s)
    }

    pub fn can_send(&self, size: usize) -> bool {
        self.bytes_in_flight + size <= self.congestion_window
    }

    pub fn available(&self) -> usize {
        self.congestion_window.saturating_sub(self.bytes_in_flight)
    }

    pub fn on_packet_sent(&mut self, size: usize) {
        self.bytes_in_flight += size;
    }

    pub fn on_packets_acked(&mut self, packets: &[SentPacket]) {
        for p in packets.iter().filter(|p| p.in_flight) {
            self.bytes_in_flight = self.bytes_in_flight.saturating_sub(p.size);
            if p.time_sent <= self.recovery_start_time {
                continue;
            }
            if self.in_slow_start() {
                self.congestion_window += p.size;
            } else {
                self.congestion_window += self.max_datagram_size * p.size / self.congestion_window.max(1);
            }
        }
    }

    pub fn on_packets_lost(&mut self, packets: &[SentPacket], now: f64) {
        let mut largest_sent = 0.0f64;
        for p in packets {
            if p.in_flight {
                self.bytes_in_flight = self.bytes_in_flight.saturating_sub(p.size);
            }
            largest_sent = largest_sent.max(p.time_sent);
        }
        if largest_sent > 0.0 && largest_sent > self.recovery_start_time {
            self.recovery_start_time = now;
            self.congestion_window =
                ((self.congestion_window as f64 * LOSS_REDUCTION_FACTOR) as usize).max(MINIMUM_WINDOW);
            self.ssthresh = Some(self.congestion_window);
            self.congestion_events += 1;
        }
    }

    pub fn describe(&self) -> Json {
        crate::obj! {
            "congestion_window" => self.congestion_window,
            "bytes_in_flight" => self.bytes_in_flight,
            "ssthresh" => self.ssthresh.map(Json::from).unwrap_or(Json::Null),
            "slow_start" => self.in_slow_start(),
            "congestion_events" => self.congestion_events,
        }
    }
}

/// Lo que hay en vuelo por espacio de numeros y lo que se perdio.
#[derive(Debug, Clone)]
pub struct LossRecovery {
    pub max_ack_delay: f64,
    pub rtt: RttEstimator,
    pub congestion: CongestionControl,
    pub sent: [BTreeMap<u64, SentPacket>; 3],
    pub largest_acked: [Option<u64>; 3],
    pub loss_time: [Option<f64>; 3],
    pub time_of_last_ack_eliciting: [Option<f64>; 3],
    pub pto_count: u32,
    pub lost_total: u64,
}

impl Default for LossRecovery {
    fn default() -> Self {
        LossRecovery {
            max_ack_delay: 0.025,
            rtt: RttEstimator::default(),
            congestion: CongestionControl::default(),
            sent: Default::default(),
            largest_acked: [None; 3],
            loss_time: [None; 3],
            time_of_last_ack_eliciting: [None; 3],
            pto_count: 0,
            lost_total: 0,
        }
    }
}

impl LossRecovery {
    pub fn on_packet_sent(&mut self, packet: SentPacket) {
        let i = packet.level.index();
        if packet.in_flight {
            self.congestion.on_packet_sent(packet.size);
        }
        if packet.ack_eliciting {
            self.time_of_last_ack_eliciting[i] = Some(packet.time_sent);
        }
        self.sent[i].insert(packet.packet_number, packet);
    }

    /// Aplica un ACK: `(reconocidos, perdidos)`. Recorre lo enviado por
    /// intervalos, asi que un ACK con rangos enormes no cuesta memoria.
    pub fn on_ack_received(
        &mut self,
        level: Level,
        ack: &AckFrame,
        ack_delay: f64,
        now: f64,
    ) -> (Vec<SentPacket>, Vec<SentPacket>) {
        let i = level.index();
        let mut newly: Vec<u64> = Vec::new();
        for (lo, hi) in ack.intervals() {
            newly.extend(self.sent[i].range(lo..=hi).map(|(n, _)| *n));
        }
        newly.sort_unstable();
        let newly_acked: Vec<SentPacket> = newly.iter().filter_map(|n| self.sent[i].remove(n)).collect();
        if newly_acked.is_empty() {
            return (Vec::new(), self.detect_lost_packets(level, now));
        }
        self.largest_acked[i] = Some(self.largest_acked[i].map_or(ack.largest, |p| p.max(ack.largest)));
        let newest = newly_acked.last().expect("not empty");
        if newest.packet_number == ack.largest && newest.ack_eliciting {
            self.rtt.update(now - newest.time_sent, ack_delay, self.max_ack_delay);
        }
        self.congestion.on_packets_acked(&newly_acked);
        self.pto_count = 0;
        let lost = self.detect_lost_packets(level, now);
        (newly_acked, lost)
    }

    /// Perdidos por orden o por tiempo (RFC 9002 seccion 6.1).
    pub fn detect_lost_packets(&mut self, level: Level, now: f64) -> Vec<SentPacket> {
        let i = level.index();
        let Some(largest) = self.largest_acked[i] else {
            return Vec::new();
        };
        let delay = self.rtt.loss_delay();
        let threshold = now - delay;
        let mut lost_numbers = Vec::new();
        let mut earliest: Option<f64> = None;
        for (number, packet) in self.sent[i].range(..=largest) {
            if *number + PACKET_THRESHOLD <= largest || packet.time_sent <= threshold {
                lost_numbers.push(*number);
            } else {
                let at = packet.time_sent + delay;
                earliest = Some(earliest.map_or(at, |e: f64| e.min(at)));
            }
        }
        let lost: Vec<SentPacket> = lost_numbers.iter().filter_map(|n| self.sent[i].remove(n)).collect();
        self.loss_time[i] = earliest;
        if !lost.is_empty() {
            self.lost_total += lost.len() as u64;
            self.congestion.on_packets_lost(&lost, now);
        }
        lost
    }

    /// Cuando despertar: la perdida pendiente mas temprana o el probe timeout.
    pub fn loss_detection_timer(&self) -> Option<f64> {
        if let Some(t) = self.loss_time.iter().flatten().copied().reduce(f64::min) {
            return Some(t);
        }
        let last = self
            .time_of_last_ack_eliciting
            .iter()
            .flatten()
            .copied()
            .reduce(f64::max)?;
        let factor = 2f64.powi(self.pto_count.min(16) as i32);
        Some(last + self.rtt.pto(self.max_ack_delay) * factor)
    }

    /// Temporizador vencido: los paquetes que necesitan sonda o reenvio.
    pub fn on_timeout(&mut self, now: f64) -> Vec<SentPacket> {
        let mut lost = Vec::new();
        for level in Level::ALL {
            if self.loss_time[level.index()].is_some_and(|t| t <= now) {
                lost.extend(self.detect_lost_packets(level, now));
            }
        }
        if !lost.is_empty() {
            return lost;
        }
        self.pto_count += 1;
        let mut probes = Vec::new();
        for level in Level::ALL {
            if let Some(p) = self.sent[level.index()].values().find(|p| p.ack_eliciting) {
                probes.push(p.clone());
            }
        }
        probes
    }

    pub fn bytes_in_flight(&self) -> usize {
        self.congestion.bytes_in_flight
    }

    pub fn describe(&self) -> Json {
        crate::obj! {
            "rtt" => self.rtt.describe(),
            "congestion" => self.congestion.describe(),
            "pto_count" => self.pto_count,
            "lost_total" => self.lost_total,
            "in_flight" => crate::obj! {
                "initial" => self.sent[0].len(),
                "handshake" => self.sent[1].len(),
                "application" => self.sent[2].len(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(n: u64, t: f64) -> SentPacket {
        SentPacket {
            packet_number: n,
            time_sent: t,
            ack_eliciting: true,
            in_flight: true,
            size: 1000,
            frames: vec![Frame::Ping],
            level: Level::Application,
        }
    }

    #[test]
    fn loss_by_order_time_and_pto() {
        let mut r = LossRecovery::default();
        for n in 0..6 {
            r.on_packet_sent(packet(n, 1.0 + n as f64 * 0.001));
        }
        assert_eq!(r.bytes_in_flight(), 6000);
        // Reconocidos 4 y 5: 0, 1 y 2 se pierden por orden; 3 queda pendiente.
        let ack = AckFrame::from_numbers(&[4, 5]).unwrap();
        let (acked, lost) = r.on_ack_received(Level::Application, &ack, 0.0, 1.05);
        assert_eq!(acked.len(), 2);
        assert_eq!(lost.iter().map(|p| p.packet_number).collect::<Vec<_>>(), vec![0, 1, 2]);
        assert!(r.rtt.samples == 1);
        assert_eq!(r.congestion.congestion_events, 1);
        let timer = r.loss_detection_timer().unwrap();
        let lost = r.on_timeout(timer + 0.001);
        assert_eq!(lost.len(), 1);
        // Nada pendiente: el siguiente vencimiento es un PTO sin sondas.
        assert!(r.on_timeout(100.0).is_empty());
        assert_eq!(r.pto_count, 1);
        // Un ACK absurdo no reserva memoria ni rompe nada.
        let huge = AckFrame {
            largest: (1 << 62) - 1,
            first_range: (1 << 62) - 1,
            ..AckFrame::default()
        };
        r.on_packet_sent(packet(6, 2.0));
        let (acked, _) = r.on_ack_received(Level::Application, &huge, 0.0, 2.01);
        assert_eq!(acked.len(), 1);
        assert_eq!(INITIAL_WINDOW, 12000);
    }
}
