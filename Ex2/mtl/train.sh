#!/bin/bash



# BEGIN YOUR CHANGES HERE
# You can specify the hyperparameters and the experiment name here.
python -m train \
  --log_dir /media/ubuntu/Data/project/DLAD_ex2_data_log/results/ \
  --dataset_root /media/ubuntu/Data/project/DLAD_ex2_data_log/Data/miniscapes/ \
  --name Default 
  # ... you can pass further arguments as specified in utils/config.py

# If you want to run multiple experiments after each other, just call the training script multiple times.
# Don't forget to check if the AWS timeout in aws_start_instances.py is still sufficient.
#  python -m mtl.scripts.train \
#    --log_dir /home/ubuntu/results/ \
#    --dataset_root /home/ubuntu/miniscapes/ \
#    --name Default

# END YOUR CHANGES HERE

# Wait a moment before stopping the instance to give a chance to debug
echo "Terminate instance in 2 minutes. Use Ctrl+C to cancel the termination..."
sleep 2m && bash aws_stop_self.sh
