import pandas as pd
import os

def remove_thinking_part(text):
    if not isinstance(text, str):
        return text
    
    parts = text.split('</think>')
    # If </think> is found, take everything after it
    if len(parts) > 1:
        text = parts[-1]
        
    return text.strip()

def main():
    files = [
        'train_with_reasoning_node0.csv',
        'train_with_reasoning_node1.csv',
        'test_with_reasoning_node0.csv',
        'test_with_reasoning_node1.csv'
    ]
    
    for file_path in files:
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            continue
            
        print(f"Processing {file_path}...")
        df = pd.read_csv(file_path)
        
        if 'reasoning' in df.columns:
            # Apply the cleaning function to the 'reasoning' column
            df['reasoning'] = df['reasoning'].apply(remove_thinking_part)
            
            # Save the processed dataframe to a new CSV file
            output_file = file_path.replace('.csv', '_cleaned.csv')
            df.to_csv(output_file, index=False)
            print(f"Saved cleaned output to {output_file}\n")
        else:
            print(f"Column 'reasoning' not found in {file_path}. Skipping...\n")

if __name__ == '__main__':
    main()
