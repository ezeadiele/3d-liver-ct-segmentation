import random

from monai.data import DataLoader
from monai.data import CacheDataset
from monai.apps import DecathlonDataset

class LiverDataLoader():
    def __init__(self, train_transforms, val_transforms, base_dir):
        self.train_transforms = train_transforms
        self.val_transforms = val_transforms

        train_data = DecathlonDataset(
            root_dir=base_dir,
            task="Task03_Liver",
            section="training",
            transform=None,
            download=False,
            cache_num=0,
        )

        val_data = DecathlonDataset(
            root_dir=base_dir,
            task="Task03_Liver",
            section="validation",
            transform=None,
            download=False,
            cache_num=0,
        )

        full_dataset = train_data + val_data
        print(f"Total: {len(full_dataset)}")  # should print 131
        
        # Make a copy of train_files prior to operations, so as to preserve original dataset order (improves determinism between runs)
        train_files = list(train_data.data)
        
        random.seed(42)
        
        random.shuffle(train_files)

        for i in range(3):  #Print first 3 entries
            print(train_files[i])
        
        valtest_files = list(val_data.data)
        
        # Shuffle validation dataset prior to splitting
        random.shuffle(valtest_files)
        
        split = int(len(valtest_files) * 0.5)
        
        val_files   = valtest_files[:split]
        test_files  = valtest_files[split:]

        print(f"Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}") 

        train_ds = CacheDataset(data=train_files, transform=self.train_transforms, cache_rate=1.0, num_workers=6)
        val_ds   = CacheDataset(data=val_files,   transform=self.val_transforms,   cache_rate=1.0, num_workers=6)
        test_ds  = CacheDataset(data=test_files,  transform=self.val_transforms,   cache_rate=1.0, num_workers=6)
        
        self.train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,  num_workers=0, pin_memory=True)
        self.val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
        self.test_loader  = DataLoader(test_ds,  batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
  

