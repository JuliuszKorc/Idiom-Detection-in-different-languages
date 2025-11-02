import pandas as pd
import ast
df = pd.read_csv('evalWithPredictions.csv')
dfGT = pd.read_csv('eval.csv')
# df = df[df['language'] == 'it']
df = df[['indices']]
dfGT = dfGT[['indices']]

indices = []
predicted_indices = []

for idx, row in df.iterrows():
    ind = ast.literal_eval(row['indices'])
    gt_ind = ast.literal_eval(
        dfGT.loc[idx, 'indices'])

    ind.sort()
    gt_ind.sort()

    predicted_indices.append(ind)
    indices.append(gt_ind)

# print(indices[0])
# print(predicted_indices[0])
correct = 0
allPreds = 0
for i in range(len(indices)):
    if indices[i] == predicted_indices[i]:
        correct += 1
    allPreds += 1

print(correct/allPreds)
# print(correct)
