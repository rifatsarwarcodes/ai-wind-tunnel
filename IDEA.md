# AI Wind Tunnel

**Status:** idea only

## Idea
Drop in a 3D shape, such as a car, wing or drone, and see the air flow around it almost instantly.

## How it would work
1. Run many traditional airflow simulations to create training data.
2. Train an AI model to predict the airflow from the shape.
3. The user uploads a shape and sees the predicted flow in 3D.
4. The view marks areas where the model is unsure.
5. A real simulation runs on request to check the prediction.

## Why
People understand it in seconds, and it shows deep learning, physics and 3D together.

## Decide later
- Tools and model type
- Which shapes to support (simple 2D shapes are the easiest start)
- How to create enough training data at a low cost
- How to measure accuracy and uncertainty
