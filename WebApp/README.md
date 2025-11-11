# CGaG Web Application

## Overview
A modern web interface for the CGaG (Cross-Domain Gaze Estimation) research platform. This application provides an intuitive, academic-focused interface for managing training, testing, and visualization of gaze estimation models.

## Quick Start

### Method 1: Simple Web Interface (Recommended)
```bash
cd WebApp
python quick_start.py
```
- ✅ **No dependencies required** - Uses Python built-in HTTP server
- ✅ **Auto port detection** - Automatically finds available port
- ✅ **Auto browser opening** - Opens browser automatically
- ✅ **Complete functionality** - System status, config list, usage guide

### Method 2: Full Web Application
```bash
cd WebApp
pip install flask flask-cors pyyaml psutil
python start.py
```
- Access: `http://localhost:8080`
- Full management interface with real-time monitoring

### Method 3: Direct Command Line
```bash
# Quick test
python ../../CGaG/train_cgag.py -s ../../CGaG/config/test_config.yaml

# Full training
python ../../CGaG/train_cgag.py -s ../../CGaG/config/real_data_config.yaml
```

## Features

### 🎯 **Academic Research Interface**
- Professional, clean design suitable for research environments
- Real-time system monitoring (GPU, CPU, Memory)
- Process management and monitoring
- Results visualization and management

### 🚀 **Core Functionality**
- **Configuration Management**: Easy selection of training configurations
- **Training Control**: Start, monitor, and manage training processes
- **Testing Interface**: Run model evaluation and testing
- **Visualization Tools**: Generate and view model visualizations
- **Results Management**: Browse and manage training checkpoints

### 💻 **Technical Features**
- **Real-time Monitoring**: Live process status updates
- **System Information**: GPU availability, memory usage, PyTorch version
- **Responsive Design**: Works on desktop and mobile devices
- **Academic Standards**: Professional interface suitable for research

## Directory Structure
```
WebApp/
├── backend/
│   └── app.py                 # Flask backend API
├── templates/
│   └── index.html             # Main web interface
├── static/                    # Static files (CSS, JS)
├── quick_start.py             # Simple HTTP server (no dependencies)
├── start.py                   # Flask application launcher
├── simple_webapp.py           # Alternative simple server
└── README.md                  # This file
```

## Configuration Files

The application supports all CGaG configuration files:

- **`test_config.yaml`**: Quick test (2 samples, 1 epoch)
- **`minimal_config.yaml`**: Minimal test (50 samples, 2 epochs)
- **`small_data_config.yaml`**: Small dataset (1000 samples, 5 epochs)
- **`real_data_config.yaml`**: Full dataset (18,952 samples, 20 epochs)
- **Custom configurations**: Any YAML configuration file

## Troubleshooting

### Common Issues

1. **Port Busy**:
   - Simple web app automatically finds available port
   - Full web app uses port 8080
   - Can manually modify port numbers

2. **Dependencies Missing**:
   ```bash
   pip install flask flask-cors pyyaml psutil torch torchvision
   ```

3. **CGaG Path Issues**:
   Ensure directory structure:
   ```
   CGaG/
   ├── CGaG/              # Source code
   └── WebApp/           # Web application
   ```

4. **Unicode Errors**:
   - All files now use UTF-8 encoding
   - Fixed emoji and special character issues

5. **Timestamp Issues (1970 Date)**:
   - Fixed: Results now show correct creation/modification dates
   - Uses file modification time instead of creation time
   - Fallback to current time if file times are unavailable

6. **Test and Visualization Not Working**:
   - Fixed: Corrected config file paths for test_cgag.py and visualize_cgag.py
   - Test results saved to: `CGaG/checkpoint/[model_name]_run/evaluation/`
   - Visualization results saved to: `CGaG/checkpoint/[model_name]_run/visualization/`
   - Ensure proper working directory (CGaG/) when running scripts

7. **Training Results Not Showing**:
   - Check `CGaG/checkpoint/` directory for model checkpoints
   - Results are organized by training run name
   - Each run contains: checkpoint/, evaluation/, visualization/ folders

### Support
For technical issues:
1. Check the process logs in the web interface
2. Verify system requirements
3. Ensure CGaG source code is properly configured

## Academic Standards

### Design Principles
- **Professional Interface**: Clean, research-appropriate design
- **Accessibility**: WCAG compliant interface
- **Documentation**: Comprehensive technical documentation
- **Separation of Concerns**: Web app completely separate from CGaG source

### Research Features
- **Reproducibility**: Clear process tracking and logging
- **Transparency**: Full visibility into system status and processes
- **Flexibility**: Support for various configurations and datasets
- **Scalability**: Designed for research environments

## License
This web application is designed for academic research purposes and follows the same licensing terms as the CGaG project.

## Citation
If you use this web interface in your research, please cite the original CGaG paper and acknowledge this web application.
