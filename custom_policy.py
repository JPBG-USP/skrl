import torch
import torch.nn as nn
import gymnasium
from skrl.models.torch import Model
from skrl.models.torch.gaussian import GaussianMixin

class CnnMlpPolicy(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device="cpu"):
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self)

        # Check if the observation space is a dictionary
        if not isinstance(observation_space, gymnasium.spaces.Dict):
            raise ValueError("The observation space must be a dictionary.")

        # CNN for image processing
        self.cnn = nn.Sequential(
            nn.Conv2d(observation_space["image"].shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Determine the size of the CNN output
        with torch.no_grad():
            cnn_output_size = self.cnn(torch.zeros(1, *observation_space["image"].shape)).shape[1]

        # MLP for combining CNN output and vector observation
        self.mlp = nn.Sequential(
            nn.Linear(cnn_output_size + observation_space["vector"].shape[0], 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, self.num_actions),
        )

        # Log standard deviation as a learnable parameter
        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))

    def compute(self, inputs, role=""):
        # Extract image and vector from the inputs
        image_obs = inputs["states"]["image"]
        vector_obs = inputs["states"]["vector"]

        # Process image with CNN
        cnn_output = self.cnn(image_obs)

        # Concatenate CNN output and vector observation
        combined_features = torch.cat([cnn_output, vector_obs], dim=1)

        # Get mean actions from MLP
        mean_actions = self.mlp(combined_features)

        return mean_actions, self.log_std_parameter, {}
