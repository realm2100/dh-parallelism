package com.dhparallelism.generator;

import com.seibel.distanthorizons.core.wrapperInterfaces.world.ILevelWrapper;

/**
 * Duck-typed accessor mixed onto Distant Horizons' {@code FullDataSourceProviderV2} so
 * {@link VirtualLodService} can inspect {@code levelWrapper} without reflection.
 */
public interface FullDataSourceProviderAccess {
    ILevelWrapper dhParallelism$getLevelWrapper();
}
