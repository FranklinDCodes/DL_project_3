import torch
import torch.nn.functional as F
from torch_geometric.datasets import Reddit2
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn.models import GAT


root = "./reddit2"
num_neighbors = ...  # fan-out per hop, one entry per GAT layer
batch_size = 64
num_epochs = 20
# ---------------------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
dataset = Reddit2(root=root)
data = dataset[0]  # single graph with train_mask / val_mask / test_mask

train_loader = NeighborLoader(
    data,
    num_neighbors=num_neighbors,
    batch_size=batch_size,
    input_nodes=data.train_mask,
    shuffle=True,
)
val_loader = NeighborLoader(
    data,
    num_neighbors=num_neighbors,
    batch_size=batch_size,
    input_nodes=data.val_mask,
)
test_loader = NeighborLoader(
    data,
    num_neighbors=num_neighbors,
    batch_size=batch_size,
    input_nodes=data.test_mask,
)

# ---------------------------------------------------------------------------
# Model + optimizer (YOU DEFINE)
# ---------------------------------------------------------------------------
model = ...      # your GAT: forward(x, edge_index) -> [num_nodes, num_classes] logits
model = model.to(device)
optimizer = ...  # built from model.parameters()


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------
def train():
    model.train()
    total_loss = 0.0
    total_examples = 0

    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        # Only the first `batch_size` nodes are the seed nodes; the rest are
        # sampled neighbors included for message passing.
        out = model(batch.x, batch.edge_index)[: batch.batch_size]
        loss = F.cross_entropy(out, batch.y[: batch.batch_size])

        loss.backward()
        optimizer.step()

        total_loss += float(loss) * batch.batch_size
        total_examples += batch.batch_size

    return total_loss / total_examples


@torch.no_grad()
def evaluate(loader):
    model.eval()
    correct = 0
    total = 0

    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index)[: batch.batch_size]
        pred = out.argmax(dim=-1)

        correct += int((pred == batch.y[: batch.batch_size]).sum())
        total += batch.batch_size

    return correct / total


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
best_val_acc = 0.0
test_acc_at_best_val = 0.0

for epoch in range(1, num_epochs + 1):
    loss = train()
    val_acc = evaluate(val_loader)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        test_acc_at_best_val = evaluate(test_loader)

    print(
        f"Epoch {epoch:03d} | loss {loss:.4f} | "
        f"val {val_acc:.4f} | test@best-val {test_acc_at_best_val:.4f}"
    )