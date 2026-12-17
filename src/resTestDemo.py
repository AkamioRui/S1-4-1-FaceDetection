import resTest_model
# import resTest_1D_analysis
# import resTest_2D_analysis

models = [
    resTest_model.ResNet([16,16,16,16]),
    resTest_model.ResNet([32,32,32,32]),
    resTest_model.ResNet([64,64,64,64]),
    resTest_model.ResNet([128,128,128,128]),
    resTest_model.ResNet([20,40,60,80]),
    resTest_model.ResNet([40,40,40,40]),
    resTest_model.ResNet([60,60,60,60]),
    resTest_model.ResNet([80,80,80,80]),
]