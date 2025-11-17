import os

def get_files_in_directory(directory_path):
    """Returns a list of files in the specified directory."""
    file_list = []
    for entry in os.listdir(directory_path):
        full_path = os.path.join(directory_path, entry)
        if os.path.isfile(full_path):
            file_list.append(entry)
    return file_list

# Example usage:
directory = "/home/jovyan/shared/sifanli/others/soiqa/SOLID/BPG/"  # Current directory
files = get_files_in_directory(directory)
print(f"Files in '{directory}': {files}")

for i in files:
    print(i[:-4])

import random

# Generate 5 unique random numbers between 1 and 10 (inclusive)
unique_numbers = random.sample(range(0, 156), k=156)
print(unique_numbers)

train_set, test_set = [], []

for i in unique_numbers[:125]:
    train_set.append(files[i][:-4])
for i in unique_numbers[125:]:
    test_set.append(files[i][:-4])

for i in train_set:
    print(i)

print('===========================')

for i in test_set:
    print(i)


