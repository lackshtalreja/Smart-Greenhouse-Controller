# 🌿 Smart Greenhouse Controller

An AI-based Smart Greenhouse Controller that simulates greenhouse environmental conditions and compares three intelligent agents to maintain plant health while minimizing energy consumption.

## 📌 Project Overview

This project demonstrates how Artificial Intelligence agents can make intelligent decisions in a simulated greenhouse environment.

The greenhouse operates over a simulated period of **30 days**, with 24 hourly steps per day. The system monitors environmental conditions and controls three devices:

- Heater
- Fan
- Sprinkler

The main objective is to maintain suitable conditions for plant growth while managing energy consumption.

## 🤖 AI Agents Implemented

### 1. Simple Reflex Agent
Makes decisions based on the current environmental conditions using predefined rules.

### 2. Model-Based Agent
Maintains an internal model of the environment and predicts future conditions before selecting actions.

### 3. Utility-Based Agent
Evaluates possible actions using a utility function to balance plant health and energy consumption.

## 🌱 Environment Features

- Temperature simulation
- Soil moisture monitoring
- Light intensity simulation
- Automatic heater, fan, and sprinkler control
- Plant health evaluation
- Energy consumption tracking
- 30-day greenhouse simulation

## 📊 Performance Comparison

The project compares all three AI agents based on:

- Average plant health
- Total energy consumption
- Agent performance over 30 simulated days

## 🛠️ Technologies Used

- Python
- Streamlit
- NumPy
- Matplotlib

## 📁 Project Structure

```text
Smart-Greenhouse-Controller/
│
├── environment.py   # Greenhouse environment and simulation
├── agent.py         # Three intelligent AI agents
├── app.py           # Streamlit dashboard and interface
└── README.md        # Project documentation
```

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
```

**2. Open the project folder**

```bash
cd Smart-Greenhouse-Controller
```

**3. Install dependencies**

```bash
pip install streamlit numpy matplotlib
```

**4. Run the application**

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 🎯 Project Objectives

- Understand intelligent agent architectures.
- Implement Simple Reflex, Model-Based, and Utility-Based agents.
- Simulate an intelligent greenhouse environment.
- Compare AI agents using plant health and energy consumption.
- Demonstrate AI-based decision-making through an interactive dashboard.

## 👨‍💻 Project Information

**Project:** Smart Greenhouse Controller

**Domain:** Artificial Intelligence

**Language:** Python

**Application:** Streamlit

**Simulation Duration:** 30 Days

**Main Concepts:** Intelligent Agents, Environment Simulation, Predictive Decision Making, Utility-Based Reasoning.

---

*Developed as an Artificial Intelligence
