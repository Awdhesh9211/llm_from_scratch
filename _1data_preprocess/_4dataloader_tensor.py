#  DATA LOADING 
print("\nDATA LOADING OUTPUTS")
from torch.utils.data import Dataset,DataLoader
import tiktoken

print("Tiktoken version :",tiktoken.__version__)   


# THis Class and functiona help to create a dataloader for training input - output tensor 

class GPTDatasetV1(Dataset):
    def __init__(self,txt,tokenizer,max_length,stride): #txt=entire_text,tokenizer, max_length=context_size ,stride=step_size
        self.input_ids=[]
        self.target_ids=[]

        # Tokenize the entire text
        token_ids=tokenizer.encode(txt,allowed_special={"<|endofText|>"})   
    
        # Create input-target pairs using sliding window
        for i in range(0,len(token_ids)-max_length,stride):
            input_chunk=token_ids[i:i+max_length]
            target_chunk=token_ids[i+1:i+max_length+1]
            self.input_ids.append(input_chunk)
            self.target_ids.append(target_chunk)

    def __len__(self):
        return len(self.input_ids) # number of input-target pairs created
        
    def __getitem__(self,idx):
        return self.input_ids[idx],self.target_ids[idx] # return input-target pair
        

def create_dataloader_v1(txt,batch_size=4,max_length=256,stride=128,suffle=True,drop_last=True,num_workers=0):
    # INITIALIZE THE TOKENIZER
    tokenizer = tiktoken.get_encoding("gpt2")

    # CRAETE A DATASET
    dataset=GPTDatasetV1(txt,tokenizer,max_length,stride)

    # CREATE A DATALOADER
    dataloader=DataLoader(dataset,batch_size=batch_size,shuffle=suffle,drop_last=drop_last,num_workers=num_workers)

    return dataloader


# STEP 1: PREPROCESS
with open("the-verdict.txt","r",encoding="utf-8") as f:
    raw_text=f.read()

# dataloader=create_dataloader_v1(raw_text,batch_size=8,max_length=4,stride=4,suffle=False)
# data_iter=iter(dataloader)
# inputs,targets=next(data_iter)
# print("IN: ",inputs)
# print("OUT:",targets)