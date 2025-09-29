import pandas as pd

# Load the datasets
fake = pd.read_csv('Fake.csv')
true = pd.read_csv('True.csv')

# Add a label column
fake['label'] = 0  # 0 for fake
true['label'] = 1  # 1 for real

# Combine the datasets
df = pd.concat([fake[['title', 'text', 'label']], true[['title', 'text', 'label']]])

# Reset index
df.reset_index(drop=True, inplace=True)

# Save the combined dataset
df.to_csv('combined_news.csv', index=False)

print("Combined dataset saved as 'combined_news.csv'.")
