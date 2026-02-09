import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

def plot_rolling_beta(ticker, market='VTWO', window=60):
    # 데이터 다운로드
    data = yf.download([ticker, market], period='2y')['Close']

    print(data.head())
    # 가격을 수익률로 변환
    returns = data.pct_change().dropna()
    print(returns.head())

    # 롤링 공분산 및 시장 분산 계산
    # window 기간 동안의 공분산과 분산을 계산
    
    rolling_cov = returns[ticker].rolling(window=window).cov(returns[market])
    rolling_var = returns[market].rolling(window=window).var()

    # 롤링 베타 계산
    rolling_beta = rolling_cov / rolling_var

    # 시각화
    plt.figure(figsize=(12, 6))
    rolling_beta.plot(label=f'{window}-Day Rolling Beta of {ticker}', color='royalblue')
    plt.axhline(1.0, color='red', linestyle='--', label='Market Beta (1.0)')
    
    plt.title(f'Time-Varying Beta Analysis: {ticker} vs {market}', fontsize=14)
    plt.ylabel('Beta Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    plot_rolling_beta('CRDO')