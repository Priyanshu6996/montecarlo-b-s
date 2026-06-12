# HDFC Bank Option Pricing Simulator

A Python-based quantitative finance project that prices European call options on HDFC Bank stock using both the Black-Scholes analytical model and Monte Carlo simulation.

The project automatically downloads historical stock price data, estimates annualized volatility from log returns, and compares theoretical option prices with simulation-based estimates.

## Features

* Real-time historical stock data retrieval using Yahoo Finance
* Historical volatility estimation from daily log returns
* Black-Scholes option pricing model
* Monte Carlo simulation for option valuation
* Antithetic Variates variance reduction technique
* Greeks calculation:

  * Delta
  * Gamma
  * Vega
  * Theta
  * Rho
* Monte Carlo convergence analysis
* Visualization of simulation convergence and terminal stock price distribution

## Technologies Used

* Python
* NumPy
* Pandas
* SciPy
* Matplotlib
* yFinance

## Output

The program generates:

1. Black-Scholes option price
2. Monte Carlo estimated option price
3. Confidence interval for simulation results
4. Greeks for the European call option
5. Convergence table across different simulation counts
6. Visual plots showing:

   * Monte Carlo convergence
   * Distribution of terminal stock prices

## Learning Outcomes

This project demonstrates concepts in:

* Quantitative Finance
* Derivative Pricing
* Stochastic Processes
* Numerical Methods
* Monte Carlo Simulation
* Risk Management
* Financial Data Analysis
