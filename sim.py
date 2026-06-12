import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import norm

# =====================================================
# STEP 1: DOWNLOAD HDFC BANK DATA
# =====================================================

ticker = "HDFCBANK.NS"

print("Downloading historical data...")

try:
    data = yf.download(
        ticker,
        start="2023-01-01",
        auto_adjust=True,
        progress=False
    )
except Exception as e:
    raise ConnectionError(f"Failed to download data: {e}")

if data.empty:
    raise ValueError(
        "No data returned. Check ticker symbol or internet connection."
    )

close = data["Close"].squeeze()

# =====================================================
# STEP 2: CALCULATE HISTORICAL VOLATILITY
# =====================================================

log_returns = np.log(close / close.shift(1)).dropna()

sigma = log_returns.std() * np.sqrt(252)

S0 = float(close.iloc[-1])

print("\nCurrent Stock Price :", round(S0, 2))
print("Annualized Historical Volatility:", round(sigma * 100, 2), "%")

# =====================================================
# STEP 3: OPTION PARAMETERS
# =====================================================

# NSE uses ₹50 strike intervals for HDFCBANK
STRIKE_INTERVAL = 50
K = round(S0 / STRIKE_INTERVAL) * STRIKE_INTERVAL

T = 30 / 365        # 30-day option
r = 0.065           # Current Indian risk-free rate estimate

print("\nOption Parameters")
print("---------------------")
print("Strike (ATM, NSE interval):", K)
print("Time to Maturity          :", round(T, 4), "years")
print("Risk-Free Rate            :", r)

# =====================================================
# STEP 4: BLACK-SCHOLES FUNCTIONS
# =====================================================

def black_scholes_call(S, K, T, r, sigma):
    """
    Black-Scholes price for a European call option.
    """
    d1 = (
        np.log(S / K) + (r + 0.5 * sigma ** 2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    call = (
        S * norm.cdf(d1)
        - K * np.exp(-r * T) * norm.cdf(d2)
    )

    return call


def greeks(S, K, T, r, sigma):
    """
    Returns Delta, Gamma, Vega, Theta, Rho for a European call.

    Vega  : per 1% change in volatility
    Theta : per calendar day (annualized / 365)
    Rho   : per 1% change in interest rate
    """
    d1 = (
        np.log(S / K) + (r + 0.5 * sigma ** 2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    delta = norm.cdf(d1)

    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))

    # Divided by 100 → per 1% vol move
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100

    # Divided by 365 → per calendar day
    theta = (
        -S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
        - r * K * np.exp(-r * T) * norm.cdf(d2)
    ) / 365

    # Divided by 100 → per 1% rate move
    rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100

    return delta, gamma, vega, theta, rho


bs_price = black_scholes_call(S0, K, T, r, sigma)

print("\nBlack-Scholes Price:", round(bs_price, 4))

# =====================================================
# STEP 5: STANDARD MONTE CARLO
# =====================================================

# Fix seed for reproducibility
np.random.seed(42)


def monte_carlo_call(S0, K, T, r, sigma, n_sim):
    """
    Standard Monte Carlo pricer for a European call.
    Returns (price, ci_lower, ci_upper, terminal_prices).
    """
    Z = np.random.normal(0, 1, n_sim)

    ST = S0 * np.exp(
        (r - 0.5 * sigma ** 2) * T
        + sigma * np.sqrt(T) * Z
    )

    payoff = np.maximum(ST - K, 0)

    price  = np.exp(-r * T) * np.mean(payoff)
    stderr = np.std(payoff, ddof=1) / np.sqrt(n_sim)

    ci_low  = price - 1.96 * stderr
    ci_high = price + 1.96 * stderr

    return price, ci_low, ci_high, ST


mc_price, lower, upper, ST_hist = monte_carlo_call(
    S0, K, T, r, sigma, n_sim=100_000
)

print("\nMonte Carlo Price     :", round(mc_price, 4))
print("95% Confidence Interval:",
      round(lower, 4), "-", round(upper, 4))
print("Absolute Error        :",
      round(abs(mc_price - bs_price), 4))

# =====================================================
# STEP 6: ANTITHETIC VARIATES
# =====================================================

def monte_carlo_antithetic(S0, K, T, r, sigma, n_sim):
    """
    Monte Carlo with antithetic variates variance reduction.
    Generates Z and -Z pairs so positive/negative shocks cancel,
    reducing estimator variance without extra simulations.
    """
    half = n_sim // 2

    Z      = np.random.normal(0, 1, half)
    Z_full = np.concatenate([Z, -Z])        # antithetic pairs

    ST = S0 * np.exp(
        (r - 0.5 * sigma ** 2) * T
        + sigma * np.sqrt(T) * Z_full
    )

    payoff = np.maximum(ST - K, 0)
    price  = np.exp(-r * T) * np.mean(payoff)

    return price


anti_price = monte_carlo_antithetic(
    S0, K, T, r, sigma, n_sim=100_000
)

print("\nAntithetic Variates Price:", round(anti_price, 4))
print("Antithetic Error          :",
      round(abs(anti_price - bs_price), 4))

# =====================================================
# STEP 7: CONVERGENCE ANALYSIS
# =====================================================

sim_counts = [100, 500, 1_000, 5_000,
              10_000, 50_000, 100_000]

mc_prices = []

# Reset seed so convergence run is independent but reproducible
np.random.seed(0)

for n in sim_counts:
    price, _, _, _ = monte_carlo_call(S0, K, T, r, sigma, n)
    mc_prices.append(price)

results = pd.DataFrame({
    "Simulations": sim_counts,
    "MC Price"   : [round(p, 4) for p in mc_prices],
    "BS Price"   : round(bs_price, 4),
    "Error"      : [round(abs(p - bs_price), 4) for p in mc_prices]
})

print("\nConvergence Table")
print(results.to_string(index=False))

# =====================================================
# STEP 8: GREEKS
# =====================================================

delta, gamma, vega, theta, rho = greeks(S0, K, T, r, sigma)

print("\nGreeks (Call Option)")
print("---------------------")
print(f"Delta : {round(delta,  4)}  (₹ change per ₹1 move in stock)")
print(f"Gamma : {round(gamma,  6)}  (Delta change per ₹1 move in stock)")
print(f"Vega  : {round(vega,   4)}  (Price change per 1% vol move)")
print(f"Theta : {round(theta,  4)}  (Price decay per calendar day)")
print(f"Rho   : {round(rho,    4)}  (Price change per 1% rate move)")

# =====================================================
# STEP 9: PLOTS
# =====================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(
    f"HDFCBANK Options Pricing  |  S₀={round(S0,2)}  K={K}  T=30d",
    fontsize=13
)

# --- Plot 1: Convergence ---
ax1 = axes[0]
ax1.plot(sim_counts, mc_prices,
         marker='o', color='steelblue', label='Monte Carlo')
ax1.axhline(bs_price, linestyle='--',
            color='tomato', label=f'Black-Scholes ({round(bs_price,2)})')
ax1.set_xscale("log")
ax1.set_title("Monte Carlo Convergence")
ax1.set_xlabel("Number of Simulations (log scale)")
ax1.set_ylabel("Option Price (₹)")
ax1.legend()
ax1.grid(True, alpha=0.4)

# --- Plot 2: Terminal price distribution ---
ax2 = axes[1]
ax2.hist(ST_hist, bins=80, color='steelblue',
         edgecolor='white', linewidth=0.3)
ax2.axvline(K, linestyle='--', color='tomato',
            label=f'Strike K={K}')
ax2.axvline(S0, linestyle=':', color='green',
            label=f'Spot S₀={round(S0,2)}')
ax2.set_title("Distribution of Terminal Stock Prices")
ax2.set_xlabel("Terminal Price ST (₹)")
ax2.set_ylabel("Frequency")
ax2.legend()
ax2.grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("hdfc_options_output.png", dpi=150, bbox_inches='tight')
plt.show()

# =====================================================

print("\nProject Completed Successfully.")