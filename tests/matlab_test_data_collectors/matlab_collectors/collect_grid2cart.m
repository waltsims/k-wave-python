recorder = utils.TestRecorder('collectedValues/grid2cart.mat');
for dim = [2, 3]
    for threshold = [0.5, 0.2]
        if dim == 2
            kgrid = kWaveGrid(10, 0.1, 20, 0.5);
            grid_data = rand(kgrid.Nx, kgrid.Ny) < threshold;
        else
            kgrid = kWaveGrid(10, 0.1, 20, 0.5, 16, 1.0);
            grid_data = rand(kgrid.Nx, kgrid.Ny, kgrid.Nz) < threshold;
        end
        [cart_data, order_index] = grid2cart(kgrid, grid_data);
        recorder.recordObject('kgrid', kgrid);
        recorder.recordVariable('cart_data', cart_data);
        recorder.recordVariable('grid_data', grid_data);
        recorder.recordVariable('order_index', order_index);
        recorder.increment();
    end
end
recorder.saveRecordsToDisk();
