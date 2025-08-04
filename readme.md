# 🚁 UAV Network Simulation

A Python simulation framework for analyzing UAV-assisted wireless communication networks with queuing theory and interference modeling.

## ✨ Features

- 📡 Three-tier network: UE → UAV → Base Station
- 📊 Performance analysis: delay, throughput, coverage
- 🔄 Realistic channel modeling with Nakagami-m fading
- 📈 Statistical Monte Carlo simulations

## 🚀 Quick Start

### Install Dependencies
```bash
pip install numpy matplotlib scipy
```

### Run Simulation
```bash
python uav_simulation.py
```

## 📊 Analysis Types

- **Buffer Size vs Delay**: Optimal buffer capacity analysis
- **UAV Density vs Performance**: Coverage-interference trade-offs  
- **Height Optimization**: Altitude vs transmission rates

## ⚙️ Key Parameters

```python
lambda_u = 50   # UE density (per km²)
lambda_w = 10   # UAV density (per km²)
K = 200         # Buffer size (packets)
hw = 200        # UAV height (meters)
```

## 📈 Output

- Console progress and numerical results
- High-resolution plots saved as PNG
- Statistical analysis across multiple trials

## 🛠️ Customization

Modify `SystemParameters()` class to adjust:
- Network densities and powers
- Channel parameters and fading
- Buffer sizes and MAC protocols
- Simulation duration and trials

