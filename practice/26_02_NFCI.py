import pandas as pd
import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from datetime import datetime, timedelta
import os
# use gemini
# have to check data integrity


# === 1. 설정 (Config) ===
SIMULATION_CAPITAL = 10000  # 시작 원금 ($10,000)

# 엑셀용 한국어 이름 매핑 (기본 10개 헷지 자산)
HEDGE_ASSETS_KR = {
    'PSQ': 'QQQ 1배 인버스',
    'SH':  'S&P500 1배 인버스',
    'DOG': '다우 1배 인버스',
    'RWM': '러셀2000 1배 인버스',
    'TLT': '미국 장기채 (20년+)',
    'IEF': '미국 중기채 (7-10년)',
    'SHY': '미국 단기채 (1-3년)',
    'BIL': '초단기 국채 (현금성)',
    'GLD': '금 (Gold)',
    'USDU': '미국 달러 (USDU)' 
}

# 차트용 영어 이름 매핑
HEDGE_ASSETS_EN = {
    'PSQ': 'QQQ 1x Inverse',
    'SH':  'S&P 1x Inverse',
    'DOG': 'Dow 1x Inverse',
    'RWM': 'Russell 1x Inv',
    'TLT': 'Treasury 20y+',
    'IEF': 'Treasury 7-10y',
    'SHY': 'Treasury 1-3y',
    'BIL': 'Treasury 0-3m',
    'GLD': 'Gold',
    'USDU': 'US Dollar'
}

# === 포트폴리오 파싱 및 데이터 생성 함수 ===
def parse_portfolio_input(input_str):
    tokens = input_str.strip().split()
    dist = {}
    
    if len(tokens) == 1:
        dist[tokens[0].upper()] = 1.0
    else:
        try:
            for i in range(0, len(tokens), 2):
                ticker = tokens[i].upper()
                weight = float(tokens[i+1])
                dist[ticker] = weight / 100.0
        except:
            print(f"입력 형식 오류: {input_str}")
            return None
    return dist

def get_weighted_data(ticker_weights, start_date):
    tickers = list(ticker_weights.keys())
    print(f"   -> 데이터 다운로드 중: {tickers}")
    
    try:
        df = yf.download(tickers, start=start_date, progress=False, auto_adjust=False)
    except Exception as e:
        print(f"다운로드 실패: {e}")
        return None

    if len(tickers) == 1:
        tgt = tickers[0]
        if isinstance(df.columns, pd.MultiIndex):
            if 'Open' in df.columns.levels[0]:
                series = df['Open'][tgt]
            else:
                series = df[tgt]
        else:
            series = df['Open']
            
        series = series.dropna()
        series.name = 'Open'
        res_df = series.to_frame()
        res_df[tgt] = series 
        return res_df

    if isinstance(df.columns, pd.MultiIndex):
        opens = df['Open']
    else:
        opens = df

    rets = opens.pct_change().fillna(0)
    
    weighted_ret = pd.Series(0, index=rets.index)
    valid_col = True
    for t, w in ticker_weights.items():
        if t in rets.columns:
            weighted_ret += rets[t] * w
        else:
            print(f"경고: {t} 데이터가 없습니다.")
            valid_col = False
    
    if not valid_col: return None

    portfolio_idx = 100 * (1 + weighted_ret).cumprod()
    portfolio_df = portfolio_idx.to_frame(name='Open')
    
    for t in tickers:
        if t in opens.columns:
            portfolio_df[t] = opens[t]
            
    return portfolio_df

# === 2. 데이터 처리 함수 ===
def get_nfci_data():
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NFCI"
    try:
        df = pd.read_csv(url, index_col=0, parse_dates=True)
        df.columns = ['NFCI']
        
        df['Delta'] = df['NFCI'].diff()
        df['Prev_Delta'] = df['Delta'].shift(1)
        
        def get_score(row):
            curr, prev = row['Delta'], row['Prev_Delta']
            if pd.isna(curr) or pd.isna(prev): return np.nan
            if prev < 0 and curr > 0: return 5
            if prev > 0 and curr < 0: return 0
            if curr < 0: return 1 if curr < prev else 2
            if curr > 0: return 3 if curr < prev else 4
            return np.nan

        df['Score'] = df.apply(get_score, axis=1)
        
        df['Prev_Score'] = df['Score'].shift(1)
        mask_1_to_2 = (df['Prev_Score'] == 1) & (df['Score'] == 2)
        df.loc[mask_1_to_2, 'Score'] = 1.5
        mask_3_to_4 = (df['Prev_Score'] == 3) & (df['Score'] == 4)
        df.loc[mask_3_to_4, 'Score'] = 3.5

        df['Final_Prev_Score'] = df['Score'].shift(1)
        df['Final_Score'] = df['Score'] + df['Final_Prev_Score']
        
        return df
    except Exception as e:
        print(f"NFCI 데이터 다운로드 실패: {e}")
        return None

# === 3. 메인 분석 함수 ===
def run_final_analysis_updated():
    print("\n=== NFCI 전략 분석기 (상세 검증 Ver) ===")
    
    stock_input = input("분석할 주식 포트폴리오 (예: TQQQ 또는 QQQ 50 NVDA 50): ").strip()
    if not stock_input: return
    stock_dist = parse_portfolio_input(stock_input)
    if not stock_dist: return
    
    component_tickers = sorted(list(stock_dist.keys()))

    if len(stock_dist) == 1:
        stock_name = list(stock_dist.keys())[0]
    else:
        stock_name = "Stock_Mix"

    hedge_input = input("추가할 사용자 헷지 포트폴리오 (엔터 시 생략, 예: USDU 50 PSQ 50): ").strip()
    custom_hedge_dist = None
    custom_hedge_name = None
    if hedge_input:
        custom_hedge_dist = parse_portfolio_input(hedge_input)
        if len(custom_hedge_dist) == 1:
            custom_hedge_name = list(custom_hedge_dist.keys())[0]
        else:
            custom_hedge_name = "USER_MIX"
            HEDGE_ASSETS_KR['USER_MIX'] = f"사용자 정의({hedge_input})"
            HEDGE_ASSETS_EN['USER_MIX'] = f"User Mix"

    start_input = input("시작 날짜 (예: 2021-01-01): ").strip()
    try:
        weeks_input = int(input("분석할 기간(주 단위, 예: 200): ").strip())
    except: return

    nfci_df = get_nfci_data()
    if nfci_df is None: return

    latest = nfci_df.iloc[-1]
    curr_status = {
        'Date': nfci_df.index[-1],
        'NFCI': latest['NFCI'],
        'Delta': latest['Delta'],
        'Prev_Score': latest['Final_Prev_Score'],
        'Curr_Score': latest['Score'],
        'Final_Score': latest['Final_Score'],
        'Action': "주식 보유 (STOCK)" if latest['Final_Score'] <= 4 else "헷지/현금 (HEDGE)"
    }

    nfci_df['Strategy_Date'] = nfci_df.index + timedelta(days=5)
    nfci_df.sort_values('Strategy_Date', inplace=True)

    start_dt = pd.to_datetime(start_input)
    data_start = start_dt - timedelta(days=120)
    
    print(f"\n[데이터 수집] 주식 데이터 처리 중...")
    stock_clean = get_weighted_data(stock_dist, data_start)
    stock_clean.index = pd.to_datetime(stock_clean.index).normalize().tz_localize(None)

    # 헷지 자산 목록: 기본 10개 + 사용자 정의
    all_hedge_tickers = list(HEDGE_ASSETS_KR.keys())
    if custom_hedge_name and custom_hedge_name == "USER_MIX":
        pass 
    elif custom_hedge_name and custom_hedge_name not in all_hedge_tickers:
        HEDGE_ASSETS_KR[custom_hedge_name] = f"사용자({custom_hedge_name})"
        HEDGE_ASSETS_EN[custom_hedge_name] = custom_hedge_name
        all_hedge_tickers.append(custom_hedge_name)

    print(f"[데이터 수집] 기본 헷지 자산 및 선택 자산 데이터 받는 중...")
    std_h_tickers = [t for t in all_hedge_tickers if t != 'USER_MIX']
    h_data = yf.download(std_h_tickers, start=data_start, progress=False, auto_adjust=False)
    h_opens = h_data['Open'] if 'Open' in h_data else h_data

    merged = pd.merge_asof(
        nfci_df, stock_clean.sort_index(),
        left_on='Strategy_Date', right_index=True, direction='forward'
    )
    merged.dropna(subset=['Open'], inplace=True)
    merged.set_index('Strategy_Date', inplace=True)
    
    merged['Stock_Ret'] = merged['Open'].pct_change().fillna(0)
    merged['Position'] = np.where(merged['Final_Score'] <= 4, 1, 0)

    sim_data = merged[merged.index >= start_dt].head(weeks_input + 1).copy()
    if len(sim_data) < 2:
        print("데이터 부족.")
        return

    sim_data.iloc[0, sim_data.columns.get_loc('Stock_Ret')] = 0

    # === 6. 시뮬레이션 ===
    print("[분석] 전략별 수익률 계산 중...")

    # (1) Buy & Hold
    bh_vals = (1 + sim_data['Stock_Ret']).cumprod() * SIMULATION_CAPITAL
    bh_vals = bh_vals.values
    bh_final = bh_vals[-1]
    bh_profit = bh_final - SIMULATION_CAPITAL
    bh_ret = (bh_final / SIMULATION_CAPITAL) - 1
    years = len(sim_data) / 52.0
    bh_cagr = (bh_final / SIMULATION_CAPITAL)**(1/years) - 1 if years > 0 else 0

    # (2) Cash Strategy
    cash_records = []
    cash_curr_val = SIMULATION_CAPITAL
    cash_cycle_start = SIMULATION_CAPITAL
    
    pos_arr = sim_data['Position'].values
    st_ret_arr = sim_data['Stock_Ret'].values
    
    for i in range(len(sim_data)):
        if i > 0:
            prev_pos = pos_arr[i-1]
            app_ret = st_ret_arr[i] if prev_pos == 1 else 0
            cash_curr_val = cash_curr_val * (1 + app_ret)
            
        curr_pos = pos_arr[i]
        action = "-"
        stock_profit = np.nan
        stock_yield = np.nan
        
        if i > 0:
            if pos_arr[i-1] == 1 and curr_pos == 0:
                action = "📉 주식매도/현금보유"
                stock_profit = cash_curr_val - cash_cycle_start
                if cash_cycle_start > 0:
                    stock_yield = stock_profit / cash_cycle_start
                cash_cycle_start = cash_curr_val
            elif pos_arr[i-1] == 0 and curr_pos == 1:
                action = "📈 현금투입/주식매수"
                cash_cycle_start = cash_curr_val
        
        record = {
            'Date': sim_data.index[i],
            'NFCI': sim_data['NFCI'].iloc[i],
            'Delta': sim_data['Delta'].iloc[i],
            'Prev_Score': sim_data['Final_Prev_Score'].iloc[i],
            'Curr_Score': sim_data['Score'].iloc[i],
            'Final_Score': sim_data['Final_Score'].iloc[i],
            'Position': "주식(Stock)" if curr_pos == 1 else "현금(Cash)",
            'Action': action,
            'Stock_Price': sim_data['Open'].iloc[i],
            'Portfolio': cash_curr_val,
            'Stock_Profit': stock_profit,
            'Stock_Yield': stock_yield
        }
        
        for t in component_tickers:
            if t in sim_data.columns:
                record[f'Stock_{t}'] = sim_data[t].iloc[i]
            else:
                record[f'Stock_{t}'] = 0
                
        cash_records.append(record)
    
    cash_details_df = pd.DataFrame(cash_records)
    cash_final = cash_curr_val
    cash_profit = cash_final - SIMULATION_CAPITAL
    cash_ret = (cash_final / SIMULATION_CAPITAL) - 1
    cash_cagr = (cash_final / SIMULATION_CAPITAL)**(1/years) - 1 if years > 0 else 0

    # (3) 헷지 자산별 시뮬레이션
    summary_res = []
    detailed_sheets = {}
    
    summary_res.append({
        'Type': 'Reference', 'Name': '단순 주식 보유 (Buy&Hold)', 
        'Final': bh_final, 'Profit': bh_profit, 'Ret': bh_ret, 'CAGR': bh_cagr
    })
    summary_res.append({
        'Type': 'Reference', 'Name': '현금 관망 (Cash Strategy)', 
        'Final': cash_final, 'Profit': cash_profit, 'Ret': cash_ret, 'CAGR': cash_cagr
    })

    target_hedges = list(std_h_tickers)
    if custom_hedge_name:
        target_hedges.append(custom_hedge_name)

    custom_hedge_df = None
    if custom_hedge_name == "USER_MIX":
        print("[데이터 수집] 사용자 정의 헷지 포트폴리오 계산 중...")
        custom_hedge_df = get_weighted_data(custom_hedge_dist, data_start)
        custom_hedge_df = custom_hedge_df[['Open']].rename(columns={'Open': 'Hedge_Open'})
        custom_hedge_df.index = pd.to_datetime(custom_hedge_df.index).normalize().tz_localize(None)

    for ht in target_hedges:
        h_name_kr = HEDGE_ASSETS_KR.get(ht, ht)
        
        if ht == "USER_MIX":
            h_df = custom_hedge_df
        else:
            if isinstance(h_opens, pd.DataFrame):
                try: series = h_opens[ht]
                except: 
                    if ht in h_opens.columns: series = h_opens[ht]
                    else: continue 
            else: series = h_opens
            
            h_df = series.to_frame(name='Hedge_Open')
            h_df.index = pd.to_datetime(h_df.index).normalize().tz_localize(None)
        
        if h_df is None or h_df.empty: continue

        t_merged_full = pd.merge_asof(
            merged.sort_index(), h_df.sort_index(),
            left_index=True, right_index=True, direction='forward'
        )
        t_merged_full['Hedge_Ret'] = t_merged_full['Hedge_Open'].pct_change().fillna(0)
        
        t_merged = t_merged_full.loc[sim_data.index].copy()
        
        t_merged.iloc[0, t_merged.columns.get_loc('Stock_Ret')] = 0
        t_merged.iloc[0, t_merged.columns.get_loc('Hedge_Ret')] = 0
        
        curr_val = SIMULATION_CAPITAL
        records = []
        cycle_start_val = SIMULATION_CAPITAL
        
        h_ret_arr = t_merged['Hedge_Ret'].values
        h_open_arr = t_merged['Hedge_Open'].values
        
        for i in range(len(t_merged)):
            if i > 0:
                prev_pos = pos_arr[i-1]
                app_ret = st_ret_arr[i] if prev_pos == 1 else h_ret_arr[i]
                curr_val = curr_val * (1 + app_ret)
            
            curr_pos = pos_arr[i]
            action = "-"
            stock_profit = np.nan
            hedge_profit = np.nan
            stock_yield = np.nan 
            hedge_yield = np.nan
            
            if i > 0:
                if pos_arr[i-1] == 1 and curr_pos == 0:
                    action = "📉 주식매도/헷지매수"
                    stock_profit = curr_val - cycle_start_val
                    if cycle_start_val > 0:
                        stock_yield = stock_profit / cycle_start_val
                    cycle_start_val = curr_val
                elif pos_arr[i-1] == 0 and curr_pos == 1:
                    action = "📈 헷지매도/주식매수"
                    hedge_profit = curr_val - cycle_start_val
                    if cycle_start_val > 0:
                        hedge_yield = hedge_profit / cycle_start_val
                    cycle_start_val = curr_val
            
            record = {
                'Date': t_merged.index[i],
                'NFCI': t_merged['NFCI'].iloc[i],
                'Delta': t_merged['Delta'].iloc[i],
                'Prev_Score': t_merged['Final_Prev_Score'].iloc[i],
                'Curr_Score': t_merged['Score'].iloc[i],
                'Final_Score': t_merged['Final_Score'].iloc[i],
                'Position': "주식(Stock)" if curr_pos == 1 else f"헷지({ht})",
                'Action': action,
                'Stock_Price': t_merged['Open'].iloc[i],
                'Hedge_Price': h_open_arr[i],
                'Portfolio': curr_val,
                'Stock_Profit': stock_profit,
                'Stock_Yield': stock_yield,
                'Hedge_Profit': hedge_profit,
                'Hedge_Yield': hedge_yield
            }
            
            for t in component_tickers:
                if t in t_merged.columns:
                    record[f'Stock_{t}'] = t_merged[t].iloc[i]
                else:
                    record[f'Stock_{t}'] = 0
                    
            records.append(record)
            
        detailed_sheets[ht] = pd.DataFrame(records)
        cagr = (curr_val/SIMULATION_CAPITAL)**(1/years)-1 if years>0 else 0
        
        summary_res.append({
            'Type': 'Hedge', 'Ticker': ht, 'Name': h_name_kr, 
            'Final': curr_val, 'Profit': curr_val - SIMULATION_CAPITAL,
            'Ret': (curr_val/SIMULATION_CAPITAL)-1, 'CAGR': cagr
        })

    # === 7. 차트 생성 ===
    print("[시각화] Top 3 차트 생성 중 (영어)...")
    
    hedge_only = [x for x in summary_res if x['Type'] == 'Hedge']
    sorted_hedge = sorted(hedge_only, key=lambda x: x['Final'], reverse=True)
    top3 = sorted_hedge[:3]
    
    plt.figure(figsize=(16, 9))
    plt.style.use('seaborn-v0_8-whitegrid')
    
    dates = sim_data.index
    cash_chart_vals = cash_details_df['Portfolio'].values
    
    plt.plot(dates, bh_vals, label=f'Buy & Hold ({stock_name})', color='gray', linestyle='--', alpha=0.5)
    plt.plot(dates, cash_chart_vals, label='Cash Strategy (Sell=Cash)', color='black', linewidth=1.5, alpha=0.8)
    
    colors = ['#FF0000', '#FF8C00', '#2CA02C']
    for i, item in enumerate(top3):
        t = item['Ticker']
        t_en = HEDGE_ASSETS_EN.get(t, t)
        vals = detailed_sheets[t]['Portfolio'].values
        plt.plot(dates, vals, label=f"Top {i+1}: {t_en} ({t})", color=colors[i], linewidth=2.5 if i==0 else 1.5)
        
    plt.title(f"{stock_name} Strategy Performance (Top 3 Hedge vs Hold)", fontsize=18, fontweight='bold')
    plt.ylabel("Portfolio Value ($)", fontsize=14)
    plt.xlabel("Date", fontsize=12)
    plt.legend(fontsize=12, loc='upper left')
    plt.grid(True, alpha=0.3)
    
    plt.gca().yaxis.set_major_formatter(mticker.StrMethodFormatter('${x:,.0f}'))
    
    chart_file = f"{stock_name}_Chart_ENG.png"
    plt.savefig(chart_file, dpi=120, bbox_inches='tight')
    plt.close()

    # === 8. 엑셀 저장 ===
    s_str = sim_data.index[0].strftime('%Y%m%d')
    e_str = sim_data.index[-1].strftime('%Y%m%d')
    excel_file = f"{stock_name}_{s_str}_{e_str}_Report_KR.xlsx"
    
    with pd.ExcelWriter(excel_file, engine='xlsxwriter') as writer:
        wb = writer.book
        
        # 스타일
        st_title = wb.add_format({'bold':True, 'font_size':14})
        st_head = wb.add_format({'bold':True, 'bg_color':'#44546A', 'font_color':'white', 'border':1, 'align':'center', 'valign':'vcenter'})
        st_sub = wb.add_format({'bold':True, 'bg_color':'#D9E1F2', 'border':1, 'align':'center'})
        st_money = wb.add_format({'num_format':'$#,##0', 'border':1})
        st_money2 = wb.add_format({'num_format':'$#,##0.00', 'border':1})
        st_pct = wb.add_format({'num_format':'0.00%', 'border':1, 'align':'center'})
        st_pct_p = wb.add_format({'num_format':'0.00%', 'font_color':'blue', 'border':1, 'align':'center'})
        st_pct_n = wb.add_format({'num_format':'0.00%', 'font_color':'red', 'border':1, 'align':'center'})

        st_nfci = wb.add_format({'num_format':'0.00000', 'border':1, 'align':'center'})
        st_num2 = wb.add_format({'num_format':'0.00', 'border':1, 'align':'center'})
        st_txt = wb.add_format({'border':1, 'align':'center'})
        st_date = wb.add_format({'num_format':'yyyy-mm-dd', 'border':1, 'align':'center'})
        st_stock_bg = wb.add_format({'bold':True, 'bg_color':'#FFC7CE', 'font_color':'#9C0006', 'border':1, 'align':'center'}) 
        st_hedge_bg = wb.add_format({'bold':True, 'bg_color':'#C6EFCE', 'font_color':'#006100', 'border':1, 'align':'center'}) 
        st_act_h = wb.add_format({'bold':True, 'bg_color':'#FFC7CE', 'font_color':'#9C0006', 'border':1}) 
        st_act_s = wb.add_format({'bold':True, 'bg_color':'#C6EFCE', 'font_color':'#006100', 'border':1}) 
        st_prof_p = wb.add_format({'bold':True, 'font_color':'blue', 'num_format':'$#,##0.00', 'border':1})
        st_prof_n = wb.add_format({'bold':True, 'font_color':'red', 'num_format':'$#,##0.00', 'border':1})

        # 시트 1: 요약
        ws = wb.add_worksheet('요약(Summary)')
        ws.merge_range('A1:G1', "★ 최신 시장 상태 (Latest Status)", st_title)
        headers_status = ['기준일자', 'NFCI값', '변동량(Delta)', '지난주점수', '이번주점수', '최종점수', '현재판정']
        for c, h in enumerate(headers_status): ws.write(1, c, h, st_sub)
        
        ws.write(2, 0, curr_status['Date'].strftime('%Y-%m-%d'), st_txt)
        ws.write(2, 1, curr_status['NFCI'], st_nfci)   
        ws.write(2, 2, curr_status['Delta'], st_nfci)  
        ws.write(2, 3, curr_status['Prev_Score'], st_num2)
        ws.write(2, 4, curr_status['Curr_Score'], st_num2)
        ws.write(2, 5, curr_status['Final_Score'], st_num2)
        
        status_fmt = st_stock_bg if "주식" in curr_status['Action'] else st_hedge_bg
        ws.write(2, 6, curr_status['Action'], status_fmt)
        
        ws.write(4, 0, f"전략별 성과 비교 (원금: ${SIMULATION_CAPITAL:,})", st_title)
        headers_perf = ['구분', '자산명', '최종 평가액', '총 수익금', '총 수익률', '연복리(CAGR)']
        for c, h in enumerate(headers_perf): ws.write(5, c, h, st_head)
        
        row = 6
        for item in summary_res:
            if item['Type'] == 'Reference':
                ws.write(row, 0, "비교군", st_txt)
                ws.write(row, 1, item['Name'], st_txt)
                ws.write(row, 2, item['Final'], st_money)
                ws.write(row, 3, item['Profit'], st_money)
                ws.write(row, 4, item['Ret'], st_pct)
                ws.write(row, 5, item['CAGR'], st_pct)
                row += 1
        
        for i, item in enumerate(sorted_hedge):
            ws.write(row, 0, f"{i+1}위", st_txt)
            ws.write(row, 1, f"{item['Name']} ({item['Ticker']})", st_txt)
            ws.write(row, 2, item['Final'], st_money)
            ws.write(row, 3, item['Profit'], st_money)
            ws.write(row, 4, item['Ret'], st_pct)
            ws.write(row, 5, item['CAGR'], st_pct)
            row += 1

        # [수정] 최근 1년 데이터 표 (Summary 시트 하단)
        # 1. 최근 52주 데이터 추출 후 '최신순'으로 내림차순 정렬
        recent_1y = merged.iloc[-52:].copy()
        recent_1y.sort_index(ascending=False, inplace=True)
        
        start_row_recent = row + 2
        ws.write(start_row_recent, 0, "★ 최근 1년 시장 지표 및 자산 가격 (Recent 1 Year - Newest First)", st_title)
        
        # [수정] 헤더에 NFCI, 변동량 추가
        headers_recent = ['날짜', 'NFCI', '변동량', '지난주', '이번주', '최종점수', '포지션', '주가(Mix)'] + [f'{t} 주가' for t in component_tickers]
        
        for c, h in enumerate(headers_recent):
            ws.write(start_row_recent + 1, c, h, st_head)
            
        for i, idx in enumerate(recent_1y.index):
            r = start_row_recent + 2 + i
            ws.write(r, 0, idx, st_date)
            # [추가] NFCI 및 Delta 기록
            ws.write(r, 1, recent_1y['NFCI'].iloc[i], st_nfci)
            ws.write(r, 2, recent_1y['Delta'].iloc[i], st_nfci)
            
            ws.write(r, 3, recent_1y['Final_Prev_Score'].iloc[i], st_num2)
            ws.write(r, 4, recent_1y['Score'].iloc[i], st_num2)
            ws.write(r, 5, recent_1y['Final_Score'].iloc[i], st_num2)
            
            final_sc = recent_1y['Final_Score'].iloc[i]
            pos_txt = "주식(Stock)" if final_sc <= 4 else "헷지/현금"
            p_fmt = st_stock_bg if final_sc <= 4 else st_hedge_bg
            ws.write(r, 6, pos_txt, p_fmt)
            
            ws.write(r, 7, recent_1y['Open'].iloc[i], st_money2)
            
            c_idx = 8
            for t in component_tickers:
                if t in recent_1y.columns:
                    val = recent_1y[t].iloc[i]
                    ws.write(r, c_idx, val, st_money2)
                else:
                    ws.write(r, c_idx, "-", st_txt)
                c_idx += 1
                
        ws.set_column(0, 8 + len(component_tickers), 12)

        # === 시트 2: 현금 관망 상세 ===
        ws_cash = wb.add_worksheet('현금 관망 상세')
        heads_cash = ['날짜', 'NFCI', '변동량', '지난주', '이번주', '최종점수', '포지션', '매매로그', '주가(Mix)'] \
                     + [f'{t} 가격' for t in component_tickers] \
                     + ['자산가치($)', '주식매도수익', '수익률(%)']
        for c, h in enumerate(heads_cash): ws_cash.write(0, c, h, st_sub)
        
        for i, row in cash_details_df.iterrows():
            r = i + 1
            ws_cash.write(r, 0, row['Date'], st_date)
            ws_cash.write(r, 1, row['NFCI'], st_nfci) 
            ws_cash.write(r, 2, row['Delta'], st_nfci) 
            ws_cash.write(r, 3, row['Prev_Score'], st_num2)
            ws_cash.write(r, 4, row['Curr_Score'], st_num2)
            ws_cash.write(r, 5, row['Final_Score'], st_num2)
            ws_cash.write(r, 6, row['Position'], st_txt)
            
            act = row['Action']
            if "주식매도" in act: fmt = st_act_h
            elif "현금투입" in act: fmt = st_act_s
            else: fmt = st_txt
            ws_cash.write(r, 7, act, fmt)
            
            ws_cash.write(r, 8, row['Stock_Price'], st_money2)
            
            col_cursor = 9
            for t in component_tickers:
                val = row.get(f'Stock_{t}', 0)
                ws_cash.write(r, col_cursor, val, st_money2)
                col_cursor += 1

            ws_cash.write(r, col_cursor, row['Portfolio'], st_money2)
            
            sp = row['Stock_Profit']
            sy = row['Stock_Yield'] 
            
            if pd.notna(sp):
                fmt = st_prof_p if sp > 0 else st_prof_n
                ws_cash.write(r, col_cursor+1, sp, fmt)
                fmt_pct = st_pct_p if sy > 0 else st_pct_n
                ws_cash.write(r, col_cursor+2, sy, fmt_pct)
            else: 
                ws_cash.write(r, col_cursor+1, "", st_txt)
                ws_cash.write(r, col_cursor+2, "", st_txt)
            
        ws_cash.set_column(0, 5, 10)
        ws_cash.set_column(7, 7, 22)
        ws_cash.set_column(8, 8 + len(component_tickers), 12)
        ws_cash.set_column(9 + len(component_tickers), 11 + len(component_tickers), 15)

        # === 시트 3+: 모든 헷지 상세 ===
        for item in sorted_hedge:
            t = item['Ticker']
            sheet_name = t[:30].replace("/", "_")
            ws = wb.add_worksheet(f"{sheet_name} 상세")
            df_d = detailed_sheets[t]
            
            heads = ['날짜', 'NFCI', '변동량', '지난주', '이번주', '최종점수', '포지션', '매매로그', '주가(Mix)'] \
                    + [f'{t} 가격' for t in component_tickers] \
                    + [f'헷지가({t})', '자산가치($)', '주식매도수익', '수익률(%)', '헷지매도수익', '수익률(%)']
            
            for c, h in enumerate(heads): ws.write(0, c, h, st_sub)
            
            for i, row in df_d.iterrows():
                r = i + 1
                ws.write(r, 0, row['Date'], st_date)
                ws.write(r, 1, row['NFCI'], st_nfci)
                ws.write(r, 2, row['Delta'], st_nfci)
                ws.write(r, 3, row['Prev_Score'], st_num2)
                ws.write(r, 4, row['Curr_Score'], st_num2)
                ws.write(r, 5, row['Final_Score'], st_num2)
                ws.write(r, 6, row['Position'], st_txt)
                
                act = row['Action']
                if "주식매도" in act: fmt = st_act_h
                elif "헷지매도" in act: fmt = st_act_s
                else: fmt = st_txt
                ws.write(r, 7, act, fmt)
                
                ws.write(r, 8, row['Stock_Price'], st_money2)

                col_cursor = 9
                for ticker_key in component_tickers:
                    val = row.get(f'Stock_{ticker_key}', 0)
                    ws.write(r, col_cursor, val, st_money2)
                    col_cursor += 1

                ws.write(r, col_cursor, row['Hedge_Price'], st_money2)
                ws.write(r, col_cursor+1, row['Portfolio'], st_money2)
                
                sp = row['Stock_Profit']
                sy = row['Stock_Yield']
                if pd.notna(sp):
                    fmt = st_prof_p if sp > 0 else st_prof_n
                    ws.write(r, col_cursor+2, sp, fmt)
                    fmt_pct = st_pct_p if sy > 0 else st_pct_n
                    ws.write(r, col_cursor+3, sy, fmt_pct)
                else: 
                    ws.write(r, col_cursor+2, "", st_txt)
                    ws.write(r, col_cursor+3, "", st_txt)
                
                hp = row['Hedge_Profit']
                hy = row['Hedge_Yield']
                if pd.notna(hp):
                    fmt = st_prof_p if hp > 0 else st_prof_n
                    ws.write(r, col_cursor+4, hp, fmt)
                    fmt_pct = st_pct_p if hy > 0 else st_pct_n
                    ws.write(r, col_cursor+5, hy, fmt_pct)
                else: 
                    ws.write(r, col_cursor+4, "", st_txt)
                    ws.write(r, col_cursor+5, "", st_txt)

            ws.set_column(0, 5, 10)
            ws.set_column(7, 7, 22)
            ws.set_column(8, 8 + len(component_tickers) + 1, 12) 
            ws.set_column(9 + len(component_tickers) + 1, 14 + len(component_tickers), 15)

    print(f"\n[성공] 엑셀 파일 저장: {excel_file}")
    print(f"[성공] 차트 파일 저장: {chart_file}")

if __name__ == "__main__":
    run_final_analysis_updated()