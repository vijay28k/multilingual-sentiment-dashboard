import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from datasets import load_dataset
from models.selective_model import SelectiveModel
from torch.optim import AdamW
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# Load dataset
dataset = load_dataset("imdb")

tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")

def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

dataset = dataset.map(tokenize, batched=True)
dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

train_loader = DataLoader(dataset["train"], batch_size=8, shuffle=True)
test_loader = DataLoader(dataset["test"], batch_size=8)

model = SelectiveModel()
model.to(device)

optimizer = AdamW(model.parameters(), lr=2e-5)
loss_fn = torch.nn.CrossEntropyLoss()

# Optional sparsity loss weight
lambda_sparsity = 0.01

# Training loop
for epoch in range(2):
    model.train()
    total_loss = 0

    for batch in tqdm(train_loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        logits, scores = model(input_ids, attention_mask)

        classification_loss = loss_fn(logits, labels)

        # Encourage sparsity (select fewer tokens)
        sparsity_loss = scores.mean()

        loss = classification_loss + lambda_sparsity * sparsity_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Loss:", total_loss/len(train_loader))

# Evaluation
model.eval()
correct = 0
total = 0
avg_selected = 0

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        logits, scores = model(input_ids, attention_mask)
        predictions = torch.argmax(logits, dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        avg_selected += scores.mean().item()

print("Accuracy:", correct/total)
print("Average Token Selection Score:", avg_selected/len(test_loader))
torch.save(model.state_dict(), "selective_model.pth")
print("Model saved successfully.")