
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

print("="*60)
print("REAL-WORLD RETAIL SALES ANALYSIS & PREDICTION")
print("="*60)

df=pd.read_csv("sales_data.csv")
print(df.head())
print("\nDataset Shape:",df.shape)
print("\nMissing Values:\n",df.isnull().sum())

df["Date"]=pd.to_datetime(df["Date"])
df["Month"]=df["Date"].dt.month

enc=LabelEncoder()
for col in ["Category","Region"]:
    df[col]=enc.fit_transform(df[col])

X=df[["Category","Region","Quantity","Discount","Profit","Month"]]
y=df["Sales"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=RandomForestRegressor(n_estimators=150,random_state=42)
model.fit(X_train,y_train)

pred=model.predict(X_test)

print("\nModel Performance")
print("------------------------------")
print("MAE :",mean_absolute_error(y_test,pred))
print("RMSE:",mean_squared_error(y_test,pred,squared=False))
print("R2  :",r2_score(y_test,pred))

plt.figure(figsize=(14,10))

plt.subplot(2,2,1)
sns.histplot(df["Sales"],bins=25,kde=True)
plt.title("Sales Distribution")

plt.subplot(2,2,2)
sns.boxplot(x=df["Quantity"])
plt.title("Quantity Distribution")

plt.subplot(2,2,3)
corr=df[["Sales","Profit","Quantity","Discount"]].corr()
sns.heatmap(corr,annot=True,cmap="Blues")
plt.title("Correlation Heatmap")

plt.subplot(2,2,4)
plt.scatter(y_test,pred,s=15)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted Sales")

plt.tight_layout()
plt.savefig("model_evaluation.png",dpi=300)
print("\nSaved model_evaluation.png")
