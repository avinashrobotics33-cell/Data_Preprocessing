import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
Dataset=pd.read_csv(r"C:\Users\Lenovo\Desktop\Pyhton_Practice\19-03-2022\Resume_Task\mobile_prices.csv")
x=Dataset.iloc[:, :-1].values
y=Dataset.iloc[:,20]
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=0)
from sklearn.preprocessing import StandardScaler
sc_x=StandardScaler()
x_train=sc_x.fit_transform(x_train)
x_test=sc_x.transform(x_test)
sc_y=StandardScaler()
y_train = sc_y.fit_transform(y_train.to_frame())
y_test=sc_y.transform(y_test.to_frame())
from sklearn.preprocessing import Normalizer
sc_x=Normalizer()
