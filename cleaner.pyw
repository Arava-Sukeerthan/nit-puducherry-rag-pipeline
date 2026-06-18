import os

def clean_ghost_spaces(directory):
    print(f"Scanning directory: {directory} for ghost characters...")
    cleaned_count = 0
    
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".py"):
                filepath = os.path.join(root, file)
                
                # Read the file
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                
                # Check for the non-breaking space
                if "\xa0" in content:
                    # Replace with a standard space
                    content = content.replace("\xa0", " ")
                    
                    # Write the cleaned content back
                    with open(filepath, "w", encoding="utf-8") as f:
                        f.write(content)
                        
                    print(f"Fixed: {filepath}")
                    cleaned_count += 1
                    
    print(f"\nDone! Cleaned {cleaned_count} files.")

if __name__ == "__main__":
    # Point this to your src folder
    clean_ghost_spaces("src")