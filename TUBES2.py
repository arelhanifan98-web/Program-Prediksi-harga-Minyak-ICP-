#program memprediksi harga minyak (versi ICP – Indonesia Crude Price)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


# 10 sub-program (def)
# tiap def mengembalikan (nilai, komentar)

def demand_program(v):
    if v > 60: return v, "Demand tinggi → mendorong harga naik"
    if v < 40: return v, "Demand rendah → menekan harga turun"
    return v, "Demand normal → efek netral"

def supply_program(v):
    if v < 40: return v, "Supply rendah → kelangkaan → harga naik"
    if v > 60: return v, "Supply berlimpah → menekan harga → turun"
    return v, "Supply normal → efek netral"

def stock_program(v):
    if v < 30: return v, "Stok/Cadangan rendah → kekhawatiran pasokan → harga naik"
    if v > 70: return v, "Stok tinggi → pasokan aman → harga turun"
    return v, "Stok normal"

def production_cost_program(v):
    if v > 60: return v, "Biaya produksi tinggi → meningkatkan tekanan harga"
    return v, "Biaya produksi normal"

def geopolitik_program(v):
    if v >= 60: return v, "Geopolitik buruk/konflik → gangguan supply → harga naik"
    if v <= 30: return v, "Geopolitik aman → menurunkan risiko → tekan harga"
    return v, "Geopolitik normal"

def opec_program(v):
    if v > 0: return v, "OPEC: pemangkasan produksi → menaikkan harga"
    if v < 0: return v, "OPEC: peningkatan produksi → menekan harga"
    return v, "OPEC stabil"

def usd_program(v):
    if v > 110: return v, "USD sangat kuat → harga minyak cenderung turun"
    if v < 95: return v, "USD lemah → harga minyak cenderung naik"
    return v, "USD stabil"

def alternative_energy_program(v):
    if v > 60: return v, "Energi alternatif meningkat → menekan permintaan minyak"
    if v < 40: return v, "Transisi lambat → permintaan minyak relatif stabil/naik"
    return v, "Energi alternatif pada level normal"

def speculation_program(v):
    if v > 200: return v, "Spekulasi pasar tinggi → volatilitas & dorongan harga"
    return v, "Spekulasi normal"

def transport_program(v):
    if v > 5: return v, "Biaya transport tinggi → menambah tekanan biaya"
    return v, "Biaya transport normal"


# helper: baca float dengan default (Enter untuk pakai default)
def read_float_default(prompt, default):
    s = input(f"{prompt} [default {default}]: ").strip()
    if s == "":
        return float(default)
    try:
        return float(s)
    except:
        print("Input tidak valid, gunakan default.")
        return float(default)


# Data contoh (built-in)
X_builtin = np.array([
    [45, 60, 50, 40, 70,  1, 100, 20, 180, 2],   # 2020
    [55, 58, 48, 42, 50,  0, 95,  25, 200, 2.5], # 2021
    [62, 55, 45, 45, 65,  1, 98,  30, 250, 3],   # 2022
    [60, 62, 60, 47, 55, -1, 102, 32, 220, 2.2], # 2023
    [63, 59, 58, 50, 40,  0, 99,  35, 210, 2.6], # 2024
    [64, 61, 57, 52, 45,  0, 97,  38, 230, 3]    # 2025
], dtype=float)

y_builtin = np.array([41.0, 70.0, 97.0, 80.0, 77.0, 68.0], dtype=float)  # harga versi ICP contoh


# 1) Latih model awal
model = LinearRegression()
model.fit(X_builtin, y_builtin)
print("Model awal dilatih pada dataset contoh (built-in).")


# 2) Input Tahun dan Faktor
print("\nMulai Prediksi Interaktif (tanpa input data historis manual)")
start_year = int(input("Masukkan tahun awal: ").strip())

print(f"\nMasukkan nilai 10 faktor untuk tahun {start_year}: (Enter = default)")
defaults = X_builtin[-1]

d = read_float_default("1) Demand (0-100)", defaults[0])
s = read_float_default("2) Supply (0-100)", defaults[1])
stock = read_float_default("3) Stok/Cadangan (0-100)", defaults[2])
pcost = read_float_default("4) Biaya produksi (index)", defaults[3])
geo = read_float_default("5) Geopolitik (0-100)", defaults[4])
opec = read_float_default("6) OPEC policy (index -5..5)", 0.0)
usd = read_float_default("7) USD Index (approx)", defaults[6])
alt = read_float_default("8) Energi alternatif (0-100)", defaults[7])
spec = read_float_default("9) Spekulasi pasar (index)", defaults[8])
transp = read_float_default("10) Transport cost (USD/bbl)", defaults[9])

harga_last_year = read_float_default("ICP tahun lalu (contoh: 76)", y_builtin[-1])

# Input ke data historis?
use_as_history = input("\nMasukkan titik ini ke data historis untuk training? (y/Enter): ").strip().lower()
if use_as_history == "y":
    X_train = np.vstack([X_builtin, [d,s,stock,pcost,geo,opec,usd,alt,spec,transp]])
    y_train = np.append(y_builtin, harga_last_year)
else:
    X_train = X_builtin.copy()
    y_train = y_builtin.copy()

model.fit(X_train, y_train)

print("\nKoefisien model terbaru:")
for name, coef in zip(["demand","supply","stock","prod_cost","geopolitik","opec","usd","alt_energy","spec","transport"], model.coef_):
    print(f" - {name}: {coef:.4f}")


# 3) Prediksi beberapa tahun ke depan
years_to_predict = int(input("\nBerapa tahun ke depan ingin diprediksi? ").strip())

pred_years = []
pred_values = []

current_features = np.array([d,s,stock,pcost,geo,opec,usd,alt,spec,transp], dtype=float)

timeline_years = [start_year]
timeline_prices = [harga_last_year]

for i in range(1, years_to_predict + 1):
    yr = start_year + i
    print(f"\n--- Prediksi Tahun {yr} ---")

    d = read_float_default("1) Demand (0-100)", current_features[0])
    s = read_float_default("2) Supply (0-100)", current_features[1])
    stock = read_float_default("3) Stok/Cadangan (0-100)", current_features[2])
    pcost = read_float_default("4) Biaya produksi (index)", current_features[3])
    geo = read_float_default("5) Geopolitik (0-100)", current_features[4])
    opec = read_float_default("6) OPEC policy (index -5..5)", current_features[5])
    usd = read_float_default("7) USD Index (approx)", current_features[6])
    alt = read_float_default("8) Energi alternatif (0-100)", current_features[7])
    spec = read_float_default("9) Spekulasi pasar (index)", current_features[8])
    transp = read_float_default("10) Transport cost (USD/bbl)", current_features[9])

    # komentar faktor
    _, c1 = demand_program(d)
    _, c2 = supply_program(s)
    _, c3 = stock_program(stock)
    _, c4 = production_cost_program(pcost)
    _, c5 = geopolitik_program(geo)
    _, c6 = opec_program(opec)
    _, c7 = usd_program(usd)
    _, c8 = alternative_energy_program(alt)
    _, c9 = speculation_program(spec)
    _, c10 = transport_program(transp)

    features = np.array([[d,s,stock,pcost,geo,opec,usd,alt,spec,transp]])
    pred_price = model.predict(features)[0]

    print(f"\nPrediksi ICP tahun {yr}: {pred_price:.2f} (Indonesia Crude Price)")
    print("Ringkasan faktor penyebab:")
    for cc in [c1,c2,c3,c4,c5,c6,c7,c8,c9,c10]:
        print(" -", cc)

    pred_years.append(yr)
    pred_values.append(pred_price)
    timeline_years.append(yr)
    timeline_prices.append(pred_price)

    X_train = np.vstack([X_train, features])
    y_train = np.append(y_train, pred_price)
    model.fit(X_train, y_train)

    current_features = np.array([d,s,stock,pcost,geo,opec,usd,alt,spec,transp])


# 4) Plot hasil
plt.figure(figsize=(10,5))
plt.plot(timeline_years, timeline_prices, marker='o',
         label='ICP (Indonesia Crude Price)')
plt.xlabel("Tahun")
plt.ylabel("ICP – Indonesia Crude Price")
plt.title(f"Prediksi ICP mulai {timeline_years[0]} → +{years_to_predict} tahun")
plt.grid(True)
plt.legend()
plt.show()


print("\nSelesai. Tahun dan nilai ICP yang diprediksi:")
for yyr, val in zip(timeline_years, timeline_prices):
    print(f" {yyr}: {val:.2f} (ICP)")
