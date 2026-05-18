class TXTParser:
# Define the class for extracting text from TXT files

    def parse(self, file_path: str) -> str:
    # Function to extract text from the file path
        
        with open(file_path, 'r', encoding='utf-8') as file:
        # Open the text file in read mode with UTF-8 encoding to support Arabic
            
            text = file.read()
            # Read the entire content of the file and store it in the variable
            
        return text
        # Return the text
