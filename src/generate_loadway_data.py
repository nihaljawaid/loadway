"""Generates the synthetic LOADWAY freight dataset (seed 42) -> loadway_data.csv"""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
n = 3000
cities = ["Karachi","Lahore","Islamabad","Rawalpindi","Faisalabad","Multan","Peshawar","Quetta","Sialkot","Hyderabad"]
vt = {"Suzuki Pickup":(1000,28,0.9),"Shehzore":(3000,38,1.0),"Mazda":(5000,48,1.1),"6-Wheeler Truck":(10000,65,1.25),"10-Wheeler Truck":(20000,85,1.5),"Trailer":(30000,110,1.8)}
cargo = ["General Goods","Food & Grocery","Construction Material","Machinery","Textile","Furniture","Agricultural Produce","Electronics"]
names = list(vt)
vehicle = rng.choice(names, n, p=[.2,.22,.2,.17,.13,.08])
dist = np.clip(rng.gamma(2.2, 130, n), 8, 1500).round(1)
cap = np.array([vt[v][0] for v in vehicle]); base = np.array([vt[v][1] for v in vehicle])
weight = (cap*rng.uniform(.25,1.0,n)).round(0)
date = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0,700,n),unit="D") + pd.to_timedelta(rng.integers(0,86400,n),unit="s")
fuel = 1 + 0.15*((date - pd.Timestamp("2024-01-01")).days/700)
fare = (2500 + dist*base*(0.7+0.3*weight/cap)*fuel + weight*0.8)*rng.normal(1,0.07,n)
fare = fare.round(0)
o = rng.choice(cities, n); d = rng.choice(cities, n)
for i in np.where(o==d)[0]: d[i] = cities[(cities.index(o[i])+rng.integers(1,10))%10]
df = pd.DataFrame({"trip_id":[f"LW{100000+i}" for i in range(n)],"date":date.strftime("%Y-%m-%d %H:%M"),
 "origin":o,"destination":d,"vehicle_type":vehicle,"cargo_type":rng.choice(cargo,n),
 "distance_km":dist,"weight_kg":weight,"fare":fare})
df.loc[rng.choice(n,45,replace=False),"weight_kg"] = np.nan
df.sort_values("date").to_csv("loadway_data.csv",index=False)
