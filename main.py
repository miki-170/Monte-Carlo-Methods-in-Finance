#libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf
import datetime


#Mikolaj's Random Walk
n=10000


xs=np.zeros(n+1)
ys=np.zeros(n+1)
xs[1:]=np.linspace(1,n,n)
ys[1:]=np.cumsum(np.random.choice([1,-1],n,p=[0.5,0.5]))

plt.plot(xs,ys)
plt.title("Random Walk")
plt.ylabel("S_n")
plt.xlabel("n")
plt.grid()
plt.show()

#non-symmetric random walks

ys1=np.zeros(n+1)
xs1=np.zeros(n+1)
xs1[1:]=np.linspace(1,n,n)
ys1[1:]=np.cumsum(np.random.choice([1,-1],n,p=[1/3,2/3]))

plt.plot(xs1,ys1)
plt.title("Non-symmetric Random Walk")
plt.ylabel("S_n")
plt.xlabel("n")
plt.grid()
plt.show()
#Mikolaj's Brownian Motion(only y-axis rescaled)

ys2=ys/np.sqrt(n)
xs2=xs
plt.plot(xs2,ys2)
plt.title("Brownian Motion(y-axis rescaled)")
plt.ylabel("S_x")
plt.xlabel("x")
plt.grid()
plt.show()

#Mikolaj's Rescaled Brownian Motion

ys2=ys/np.sqrt(n)
xs2=xs/n
plt.plot(xs2,ys2)
plt.title("Brownian Motion")
plt.ylabel("S_x")
plt.xlabel("x")
plt.grid()
plt.show()

#Mikolaj's Geometric Brownian Motion
t=1
dt=t/n

t_axis=np.linspace(0,1,n+1)
dB=np.random.normal(0,np.sqrt(dt),n)

B=np.zeros(n+1)
B[0]=0
B[1:]=np.cumsum(dB)+B[0]

plt.plot(t_axis,B)
plt.title("Brownian Motion from definition")
plt.grid()
plt.show()

#calculating volatility and drift from historical data

meta = yf.Ticker("META")
year=datetime.timedelta(days=365)
end_date=datetime.date.today()

start_date=end_date-year

data = meta.history(start= start_date,end=end_date)
prices=data['Close'].values
z = np.log(prices[1:] / prices[:-1])

#Calculating daily alpha

alpha=z.sum()/len(z)
diff=(z-alpha)**2
variance=diff.sum()/(len(diff)-1)

#Calculating daily volatility

vol=np.sqrt(variance)

#Calculating daily drift

drift = alpha+1/2*variance

#Total drift and total volatility over time:

tdrift=len(prices)*drift
tvol=np.sqrt(len(prices))*vol

#Simulating using GBM

K=prices[-1] #Strike Price

N=len(prices)
T=1
dt=T/N
t_axis=np.linspace(0,1,N+1)

european_payoff_call=0
european_payoff_put=0
asian_payoff_call=0
asian_payoff_put=0

ends=np.zeros(n)
plt.figure(figsize=(10, 6))
#European Option Price
for i in range(n):

  dB=np.random.normal(0,np.sqrt(dt),N)
  B=np.zeros(N+1)
  B[0]=0
  B[1:]=np.cumsum(dB)

  S = np.zeros(N+1)
  S[0] = prices[-1]
  S=S[0]*np.exp((tdrift-1/2*tvol**2)*t_axis+tvol*B)
  av=S.mean()
  plt.plot(t_axis*12,S)

  european_payoff_call+=max(S[-1]-K,0)
  european_payoff_put+=max(K-S[-1],0)

  asian_payoff_call+=max(av-K,0)
  asian_payoff_put+=max(K-av,0)


european_payoff_call/=n
european_payoff_put/=n
asian_payoff_call/=n
asian_payoff_put/=n

Option_price_european_call=np.exp(-tdrift*T)*european_payoff_call
Option_price_european_put=np.exp(-tdrift*T)*european_payoff_put
Option_price_asian_call=np.exp(-tdrift*T)*asian_payoff_call
Option_price_asian_put=np.exp(-tdrift*T)*asian_payoff_put

Answer=pd.Series([Option_price_european_call, Option_price_european_put, Option_price_asian_call, Option_price_asian_put], index=["Option_price_european_call","Option_price_european_put","Option_price_asian_call","Option_price_asian_put"])

print(Answer)

plt.title("Monte Carlo 'Meta' Price Simulation")
plt.xlabel("Months Ahead")
plt.ylabel("Price in USD")
plt.xlim(0, 12)
plt.grid()
plt.show()