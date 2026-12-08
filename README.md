## Recreation

*Install*

pip install git+https://github.com/FranklinDCodes/DL_project_3.git

*Specialist*

To run the specialist, setup the python env in the level above the repo by running `env_management/setup_venv.sh`. Then the model can be trained on the cluster with `sbatch exe/run.sh configs/specialist/spec_9_lower_lr.yaml`. I didn't get a good chance to really tests this script but it should work.

*Generalist*

The generalist needs a different requirement for dlg which is tricky library. You can set it up with conda by running `env_management/setup_conda.sh`, `conda activate gnn_env`, and fine tune the generalist with `sbatch exe/ft_run.sh configs/generalist/gen_1_lora.yaml`.


## Problem

*What the model predicts, and why it's worth doing.*

The goal is to take a Reddit post and try to classify which subreddit it came from. There are 41 different subreddits and the model needs to use the information about the post, and other posts made by the same user, to determine which one it was posted in. This problem seems to be at least a somewhat common benchmark for GNNs, although I don't think it holds any real world value.

## Data

*The source, its size, and how I split it into training, validation and test sets.*

I got the dataset from torch_geometric, though it is also on Kaggle. The dataset has about 232k nodes and 23.2M edges. The dataset has a built-in train, validation, and test portion of the graph.

## Metric

*How success is measured, and why that metric fits the problem.*

Success is measured as accuracy on the test graph. Since there isn't a specific application for this model that I can think of, I couldn't think of a more specific metric that would better suit the problem. None of the subreddits seem to be more important than the other so I think an even accuracy measure is sufficient.

## Related Work

*How others have solved this problem or similar ones, and what I took from them.*

A paper that largely influenced my architecture was a paper on analysis of climate related media [[1]](#references). I looked at this paper originally because it also had an input space that was NL, but later I discovered that the Reddit2 dataset was already encoded. I borrowed the specific Graph Attention architecture from this paper. Original Graph Attention as outlined in the original paper [[2]](#references) uses only 1 weight projection and concatenates across the output of all heads. The climate paper use 2 weight projections (K/V and Q) and applies ELU to the attention weights and to the concatenated output.

## The Specialist

*The architecture and how each design choice follows from the data, the task and its invariances; then how I trained it (augmentation, regularization, learning-rate schedule, early stopping), with the training and validation curves.*

For the model architecture, I used a residual block network. Each block had a layer norm, a multi-head GAT layer, and a down projection to bring the concatenated GAT output back to the stream size. Adding an activation proved to be harmful, presumably since the GAT already contains non-linearity with ELU. The best model had a stream size of 128 (and attention projection sizes of the same) and was 100 blocks deep, with each blocks having 4 attention heads and 40% dropout. The GAT is invariant to permutation, which was my main concern for attention with graph nodes, so I don't see any other needed invariances. I trained it with dropout in the attention layer for regularization, cosine annealing for the LR, and took the model from the epoch with the best validation accuracy after 20 epochs. I used a NeighborLoader dataloader from PyTorch. This builds a graph by sampling batch_size nodes from the train graph and then collecting a certain number of neighbors to build out the graph more. I did batches of size 64, taking 32 neighbors at one hop, and 16 at 2 hops. I was mostly motivated by trying to build a relatively small graph so I didn't run out of memory.

![Specialist learning curve](analysis/spec_learning_curves.png)

Here are the learning curves for the model trained with `configs/specialist/spec_9_lower_lr.yaml`. If I had more time, I wonder if the model could've benefitted from even more training.

## The Generalist

*Which foundation model and why it's the most appropriate, the adaptation method, and what was trained and what was frozen.*

I used GraphFPN. I chose it mostly because this survey paper [[3]](#references) found that it did best across a series of different tasks when fine tuned. I tried to use GraphAny at one point (which did worse in that survey by the way), but it's an unusual architecture that is not as meaningfully fine-tunable. I tried full fine tuning a GraphFPN checkpoint that I loaded through the GraphFPN module, and I also tried freezing the model and using LoRA on all of its attention parameters. Surprisingly, after a similar number of epochs, LoRA actually did better and was not significantly faster. If I had more time on this project I would want to investigate further why that is. This LoRA application has about 1/200th of the trainable parameters of the full model.

There were a few disparities between the foundation model and the specialist that are worth noting here. First, GraphFPN is built such that it is trained to take in context (C) nodes which are labeled, and query (Q) nodes which are unlabeled, and predict the class of the Q nodes. This means when GraphFPN was tested with the test nodes, it also received the full labeled training dataset as input. To match these conditions during training, each training sub-graph randomly chose an amount of C nodes out of the batch to label, such that the ratio C/G would match the ratio of training nodes to test nodes. Having this labeled data as input for the test arguably gives this model an unfair advantage. The other disparity is that GraphFPN model is designed for a relatively small number of output classes (5-10), and when you try to use more, the model library actually throws an error telling you to init the model as an ensemble. As a result, I ended up training the model as an ensemble of 5 which made training much more memory and time costly. Between the many hours messing with the python env (one of the libs is deprecated), and the long train times I wasn't able to train the foundation models as long as I would have liked. This also made me use smaller batches so that I didn't run out of memory.

The LoRA version was trained with LoRA on the attention matrices, rank 8, and alpha of 16. Under advisement of the GraphFPN paper [[4]](#references), I used PCA to reduce the dimensionality of the input from 602 to 64, and added a weight decay of 0.1. I set the scheduler to go for 10 epochs, but I only had time to complete 5 of the epochs.

![Generalist learning curve](analysis/gen_learning_curves.png)

## Results

*Test performance, parameters trained and compute used for both models.*

| Model | Best epoch | Test accuracy | Parameters trained | Total model parameters | Time to best epoch |
|---|---:|---:|---:|---:|---:|
| Deep residual GAT model | 18 | 0.9625 | 19.9M | 19.9M | 8h |
| LoRA with GraphFPN | 5 | 0.8945 | 111k | 20.2M | 13h |

## Interpretation

*Why the comparison came out as it did, and what each model brought that the other lacked.*

I think that the foundation model really needed more of a fair shake. Perhaps I could've added a head that upscaled the number of classes that it had, that way I wouldn't have had to use an ensemble and I could train it more extensively. It makes sense that the deep GAT did better with more training when you consider that the foundation model isn't actually any bigger than mine. I feel like this experiment doesn't quite show if a generalist can beat a specialist due to the various disparities, but in-so-far as it does, this is definitely looking better on the specialist side. I think the architecture used for the specialist worked surprisingly well, and I saw a lot of improvement when I shrank the hidden dimension (to save memory) and made the model deeper during my experiments. It seems like there is a lot to gain on this task with depth, and I believe my model is deeper than the foundation model. One experiment that I would like to do, would be to add some pre-training on other tasks to the specialist to make it more of a foundation model. Since there are some unresolvable disparities between the 2 models tested here, I think it would be a nice interesting comparison to see if a model with the exact architecture of my specialist benefits from a more general training.

## References

1. <https://arxiv.org/pdf/2407.07038>
2. <https://arxiv.org/pdf/1710.10903>
3. <https://arxiv.org/pdf/2606.24509>
4. <https://arxiv.org/pdf/2509.21489>