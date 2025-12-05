import pandas as pd 
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("skincare.csv")
df = df.drop(columns=['Title','Number of items','Link'])

X = df.iloc[:,0:5]
y = df.iloc[:,-1]

print(f"y dtype: {y.dtype}")
print(f"y unique values: {y.unique()}")

categorical_cols = X.select_dtypes(include=['object']).columns
numerical_cols = X.select_dtypes(exclude=['object']).columns

X_encoded = pd.get_dummies(X, drop_first=True)

if y.dtype == 'object':
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y)
    
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state= 42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

KNN = KNeighborsClassifier(n_neighbors=5)
HGBC = HistGradientBoostingClassifier(random_state=42)

for a in [KNN, HGBC]:
    a.fit(X_train,y_train)
    
    y_pred = a.predict(X_test)
    print(a)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.2%}")