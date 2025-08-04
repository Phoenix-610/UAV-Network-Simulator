import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gamma
from typing import List, Tuple, Optional
import warnings

class SystemParameters:
    def __init__(self):
        # Path loss exponents
        self.alpha_u = 3  # Uplink
        self.alpha_b = 2  # Backhaul (mmWave)
        
        # Transmit powers (W)
        self.P_max_UE = 1  # Maximum UE transmit power
        self.P_w = 5      # UAV transmit power
        
        # Network densities (per km²)
        self.lambda_u = 50  # UE density
        self.lambda_w = 10  # UAV density
        self.lambda_b = 1   # BS density
        
        # Bandwidths (Hz)
        self.Bu = 2e6   # Uplink bandwidth
        self.Bb = 20e6  # Backhaul bandwidth
        
        # Heights (m)
        self.hw = 200  # UAV height
        self.hb = 50   # BS height
        
        # Nakagami-m parameters
        self.mu = 1  # Uplink
        self.mb = 3  # Backhaul
        
        # Buffer parameters
        self.K = 200      # Buffer size (packets)
        self.s = 1000     # Packet size (bits)
        self.Tf = 0.1     # Time slot duration (s)
        
        # MAC layer parameters
        self.psr = 0.3    # Probability of uplink reception
        self.prd = 0.7    # Probability of backhaul transmission
        
        # Noise and threshold parameters
        self.noise_dbm = -174  # Noise power density (dBm/Hz)
        self.rho_w = -40      # Received signal threshold (dBm)

class UAVNetwork:
    def __init__(self, params: SystemParameters):
        self.params = params
        self.noise_u = self._calculate_noise(self.params.Bu)
        self.noise_b = self._calculate_noise(self.params.Bb)
        
    def _calculate_noise(self, bandwidth: float) -> float:
        """Calculate noise power for given bandwidth"""
        return 10**((self.params.noise_dbm - 30)/10) * bandwidth
    
    def generate_ppp(self, lambda_density: float, area_size: float) -> np.ndarray:
        """Generate Poisson Point Process - Fixed to handle zero points correctly"""
        area = (area_size/1000)**2  # Convert to km²
        num_points = np.random.poisson(lambda_density * area)
        
        if num_points == 0:
            return np.empty((0, 2))  # Return empty array instead of forcing 1 point
        
        return np.random.uniform(0, area_size, (num_points, 2))
    
    def calculate_distance(self, p1: np.ndarray, p2: np.ndarray, height: float = 0) -> float:
        """Calculate 3D distance including height difference - with input validation"""
        if p1.size == 0 or p2.size == 0:
            return float('inf')
        
        # Ensure we're working with 2D points
        p1_2d = p1[:2] if len(p1) > 2 else p1
        p2_2d = p2[:2] if len(p2) > 2 else p2
        
        return np.sqrt(np.sum((p1_2d - p2_2d)**2) + height**2)
    
    def generate_nakagami_fading(self, m: int, size: int = 1) -> np.ndarray:
        """Generate Nakagami-m fading samples - return array consistently"""
        return gamma.rvs(m, scale=1/m, size=size)
    
    def calculate_uplink_rate(self, distance: float, fading: float, interference: float) -> float:
        """Calculate uplink transmission rate with numerical stability"""
        if distance == 0 or np.isinf(distance):
            return 0.0
            
        Pr = self.params.P_max_UE * fading / (distance**self.params.alpha_u)
        sinr = Pr / (interference + self.noise_u + 1e-15)  # Add small epsilon for numerical stability
        return float(self.params.Bu * np.log2(1 + sinr))
    
    def calculate_backhaul_rate(self, distance: float, fading: float, interference: float) -> float:
        """Calculate backhaul transmission rate with numerical stability"""
        if distance == 0 or np.isinf(distance):
            return 0.0
            
        Pr = self.params.P_w * fading / (distance**self.params.alpha_b)
        sinr = Pr / (interference + self.noise_b + 1e-15)  # Add small epsilon for numerical stability
        return float(self.params.Bb * np.log2(1 + sinr))
    
    def calculate_interference(self, points: np.ndarray, target: np.ndarray, 
                             height: float, alpha: float, power: float) -> float:
        """Calculate aggregate interference at target from points - improved version"""
        if len(points) == 0:
            return 0.0
        
        distances = np.array([self.calculate_distance(p, target, height) for p in points])
        
        # Filter out infinite distances
        valid_distances = distances[np.isfinite(distances)]
        if len(valid_distances) == 0:
            return 0.0
            
        fadings = self.generate_nakagami_fading(self.params.mu, len(valid_distances))
        
        # Calculate interference from all valid points
        interference = np.sum(power * fadings / (valid_distances**alpha + 1e-15))  # Add epsilon
        
        return float(interference)

class Simulation:
    def __init__(self, network: UAVNetwork, area_size: float = 1000):
        self.network = network
        self.area_size = area_size
        
    def run_simulation(self, num_slots: int = 1000) -> Tuple[float, float]:
        """Run main simulation with improved error handling"""
        try:
            # Generate network nodes
            ues = self.network.generate_ppp(self.network.params.lambda_u, self.area_size)
            uavs = self.network.generate_ppp(self.network.params.lambda_w, self.area_size)
            bss = self.network.generate_ppp(self.network.params.lambda_b, self.area_size)
            
            # Handle edge cases where no nodes are generated
            if len(ues) == 0 or len(uavs) == 0 or len(bss) == 0:
                return 0.0, 0.0
                
            # Initialize buffers and statistics
            buffers = np.zeros(len(uavs), dtype=int)
            packet_arrivals = 0
            packet_departures = 0
            packet_delays = []
            uplink_rates = []
            backhaul_rates = []
            
            # Run simulation for specified number of time slots
            for slot in range(num_slots):
                # Uplink transmission phase
                for ue_idx, ue in enumerate(ues):
                    # Find nearest UAV
                    distances = np.array([self.network.calculate_distance(ue, uav, self.network.params.hw) 
                                        for uav in uavs])
                    
                    if len(distances) == 0 or not np.any(np.isfinite(distances)):
                        continue
                        
                    nearest_uav_idx = np.argmin(distances)
                    
                    # Check if we can transmit to this UAV
                    if (np.random.rand() < self.network.params.psr and 
                        buffers[nearest_uav_idx] < self.network.params.K):
                        
                        # Calculate interference from other UEs
                        other_ues = np.delete(ues, ue_idx, axis=0) if len(ues) > 1 else np.empty((0, 2))
                        interference = self.network.calculate_interference(
                            other_ues,
                            uavs[nearest_uav_idx],
                            self.network.params.hw,
                            self.network.params.alpha_u,
                            self.network.params.P_max_UE
                        )
                        
                        # Calculate uplink rate with fading
                        fading = self.network.generate_nakagami_fading(self.network.params.mu, 1)[0]
                        rate = self.network.calculate_uplink_rate(
                            distances[nearest_uav_idx], 
                            fading,
                            interference
                        )
                        
                        # Calculate number of packets - FIXED buffer overflow issue
                        available_buffer = self.network.params.K - buffers[nearest_uav_idx]
                        packets_from_rate = int(rate * self.network.params.Tf / self.network.params.s)
                        packets_to_send = min(available_buffer, max(0, packets_from_rate))  # Changed max(1, ...) to max(0, ...)
                        
                        if packets_to_send > 0:  # Only send if we calculated packets to send
                            buffers[nearest_uav_idx] += packets_to_send
                            packet_arrivals += packets_to_send
                            uplink_rates.append(rate)
                
                # Backhaul transmission phase
                for i, uav in enumerate(uavs):
                    if buffers[i] > 0 and np.random.rand() < self.network.params.prd:
                        # Find nearest BS
                        distances = np.array([self.network.calculate_distance(uav, bs, 
                                            abs(self.network.params.hb - self.network.params.hw)) 
                                            for bs in bss])
                        
                        if len(distances) == 0 or not np.any(np.isfinite(distances)):
                            continue
                            
                        nearest_bs_idx = np.argmin(distances)
                        
                        # Calculate interference from other UAVs
                        other_uavs = np.delete(uavs, i, axis=0) if len(uavs) > 1 else np.empty((0, 2))
                        interference = self.network.calculate_interference(
                            other_uavs,
                            bss[nearest_bs_idx],
                            abs(self.network.params.hb - self.network.params.hw),
                            self.network.params.alpha_b,
                            self.network.params.P_w
                        )
                        
                        # Calculate backhaul rate with fading
                        fading = self.network.generate_nakagami_fading(self.network.params.mb, 1)[0]
                        rate = self.network.calculate_backhaul_rate(
                            distances[nearest_bs_idx],
                            fading,
                            interference
                        )
                        
                        # Calculate packets that can be sent
                        packets_from_rate = int(rate * self.network.params.Tf / self.network.params.s)
                        packets_sent = min(buffers[i], max(0, packets_from_rate))  # Changed max(1, ...) to max(0, ...)
                        
                        if packets_sent > 0:  # Only process if packets are actually sent
                            buffers[i] -= packets_sent
                            packet_departures += packets_sent
                            packet_delays.extend([slot * self.network.params.Tf] * packets_sent)
                            backhaul_rates.append(rate)
            
            # Calculate metrics with proper error handling
            avg_delay = np.mean(packet_delays) if packet_delays else 0.0
            avg_uplink_rate = np.mean(uplink_rates) if uplink_rates else 0.0
            avg_backhaul_rate = np.mean(backhaul_rates) if backhaul_rates else 0.0
            avg_rate = min(avg_uplink_rate, avg_backhaul_rate) if avg_uplink_rate > 0 and avg_backhaul_rate > 0 else 0.0
            
            return avg_delay, avg_rate
            
        except Exception as e:
            warnings.warn(f"Simulation error: {e}")
            return 0.0, 0.0

def run_analysis():
    """Run different analysis scenarios with improved error handling"""
    np.random.seed(42)  # For reproducibility
    
    # Create base parameters
    params = SystemParameters()
    network = UAVNetwork(params)
    simulation = Simulation(network)
    
    num_slots = 1000
    num_trials = 5
    
    print("Starting UAV Network Analysis...")
    
    # 1. Buffer size analysis
    print("\n1. Buffer Size Analysis...")
    buffer_sizes = np.linspace(100, 600, 6).astype(int)
    delays_buffer = []
    
    for buffer_size in buffer_sizes:
        print(f"  Testing buffer size: {buffer_size}")
        params.K = buffer_size
        trials_results = []
        
        for trial in range(num_trials):
            delay, _ = simulation.run_simulation(num_slots=num_slots)
            trials_results.append(delay)
        
        avg_delay = np.mean([d for d in trials_results if d > 0])  # Only consider valid delays
        delays_buffer.append(avg_delay if not np.isnan(avg_delay) else 0)
    
    # 2. UAV density analysis
    print("\n2. UAV Density Analysis...")
    densities = [1, 5, 10, 20, 50, 100, 200]
    delays_density = []
    original_density = params.lambda_w
    
    for density in densities:
        print(f"  Testing UAV density: {density}")
        params.lambda_w = density
        trials_results = []
        
        for trial in range(num_trials):
            delay, _ = simulation.run_simulation(num_slots=num_slots)
            trials_results.append(delay)
        
        avg_delay = np.mean([d for d in trials_results if d > 0])
        delays_density.append(avg_delay if not np.isnan(avg_delay) else 0)
    
    params.lambda_w = original_density  # Reset
    
    # 3. Height analysis
    print("\n3. UAV Height Analysis...")
    heights = [100, 200, 300, 400, 500, 600]
    rates_height = []
    original_height = params.hw
    
    for height in heights:
        print(f"  Testing UAV height: {height}m")
        params.hw = height
        trials_results = []
        
        for trial in range(num_trials):
            _, rate = simulation.run_simulation(num_slots=num_slots)
            trials_results.append(rate)
        
        avg_rate = np.mean([r for r in trials_results if r > 0])
        rates_height.append(avg_rate if not np.isnan(avg_rate) else 0)
    
    params.hw = original_height  # Reset
    
    # Print results summary
    print("\n=== RESULTS SUMMARY ===")
    print(f"Buffer Sizes: {buffer_sizes}")
    print(f"Delays: {delays_buffer}")
    print(f"UAV Densities: {densities}")
    print(f"Delays: {delays_density}")
    print(f"Heights: {heights}")
    print(f"Rates: {rates_height}")
    
    # Create improved plots
    plt.figure(figsize=(18, 6))
    
    # 1. Buffer Size vs Delay
    plt.subplot(1, 3, 1)
    plt.plot(buffer_sizes, delays_buffer, marker='o', color='blue', linewidth=2.5, markersize=8)
    plt.title('Average Queuing Delay vs Buffer Size', fontsize=14, fontweight='bold')
    plt.xlabel('Buffer Size (packets)', fontsize=12)
    plt.ylabel('Average Delay (s)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Log scale for better visualization
    
    # 2. UAV Density vs Delay
    plt.subplot(1, 3, 2)
    plt.plot(densities, delays_density, marker='s', color='orange', linewidth=2.5, markersize=8)
    plt.title('Average Queuing Delay vs UAV Density', fontsize=14, fontweight='bold')
    plt.xlabel('UAV Density (per km²)', fontsize=12)
    plt.ylabel('Average Delay (s)', fontsize=12)
    plt.xscale('log')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    # 3. UAV Height vs Transmission Rate
    plt.subplot(1, 3, 3)
    plt.plot(heights, rates_height, marker='^', color='green', linewidth=2.5, markersize=8)
    plt.title('Average Transmission Rate vs UAV Height', fontsize=14, fontweight='bold')
    plt.xlabel('UAV Height (m)', fontsize=12)
    plt.ylabel('Average Rate (bps)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
    
    plt.tight_layout()
    plt.savefig('improved_simulation_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\nAnalysis completed! Results saved to 'improved_simulation_results.png'")

if __name__ == "__main__":
    run_analysis()