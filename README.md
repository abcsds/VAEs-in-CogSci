# Variational Autoencorders talk at the RealRaum
__Graz October 2025__

Title: Variational Autoencorders: the cognitive scientist's favorite deep learning tool

Abstract:
Variational Autoencoders (VAEs) were first introduced as early concept learners in the vision domain[@higgins2016early]. Since then, they have become a staple tool in generative modeling, representation learning, and unsupervised learning more broadly. Their use as analogues of human cognition is one of the first steps towards the understanding of more complex cognitive models leading up to models of human brain function and behavior. As part of a series of talks on cognitive science and deep learning at the RealRaum in Graz, this presentation will focus on the role of VAEs in cognitive science research.


Topics:
 - Supervised vs. unsupervised learning
 - Deep Learning basics: classifiers and backpropagation
 - Autoencoders: architecture, training, embedding, and generative modeling
 - Variational Autoencoders: statistical latent space, and the reparametrization trick
 - Training VAEs: loss functions, optimization, and the KL divergence
 - Concept learning: VAEs in cognitive science

In this 30 min talk, we will touch on the basic concepts necessary to study variational autoencoders, as well as some of their connections to their use in cognitive science research.
The talk is intended for an audience with some familiarity with concepts in physics and mathematics. Machine learning and deep learning knowledge is helpful, but no prior knowledge of VAEs is assumed. Python examples and visualizations will be presented throughout the talk to illustrate key concepts. Models will be implemented using PyTorch, a common deep learning framework in both research and industry. Open time will be provided for questions and discussion.

## Running the code

Install the required packages via pip:

```bash
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```
