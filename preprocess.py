import pandas as pd
import numpy as np

filepath = r'A:\Projects\ML Project\Data\fer2013.csv'
df = pd.read_csv(filepath)
X = []
y = []

for index, row in df.iterrows():
    pixels = np.array(row['pixels'].split(), dtype='float32').reshape(48,48)
    X.append(pixels)
    y.append(row['emotion'])

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

np.save('data/X.npy', X)
np.save('data/y.npy', y)
